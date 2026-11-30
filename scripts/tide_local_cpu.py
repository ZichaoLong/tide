"""Bind account runq CPU attempts to the same R3 authority and East object archive."""
from __future__ import annotations

import base64
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from tide_cloud_allocation import PREFIX, REPO, wire
from tide_cloud_dispatch import LOCAL_CPU, descriptor, object_key, objects_needed, reserve_claim
from tide_cloud_node import hydrate
from tide_cloud_results import admit_result
from tide_portable import ident, read, require, sha, write

RUNQ = Path.home() / ".local/bin/runq"
ARTIFACTS = ("project-verdict.json", "result.json", "runtime-first-update.json", "steps.jsonl",
             "health.jsonl", "validation.jsonl", "work.jsonl", "checkpoint.json", "failure.json")
LIVE = {"queued", "reserved", "starting", "running"}


def queue():
    r = subprocess.run([str(RUNQ), "--json", "status"], capture_output=True, check=True, timeout=30)
    data = json.loads(r.stdout)
    require(data["dispatcher"] == "active", "account runq dispatcher is unavailable")
    return data


def withdraw_unstarted_formals(area, observed, claims):
    """Withdraw only untouched legacy CPU reservations. A racing worker keeps its owner."""
    reason = "unstarted legacy B reservation returned for segmented training"
    candidates = [(j,c) for j in observed["jobs"] if (c:=claims.get(j["job_key"])) and
                  c["job"]==LOCAL_CPU and c["status"]=="dispatched" and c["row"]["phase"]=="b"
                  and not c["row"].get("prior_results") and not c["row"].get("resume")
                  and j["state"] in ("queued","cancelled") and j["id"]==c.get("local_runq_id")]
    if not candidates:
        return []
    sys.path.insert(0,str(RUNQ.resolve().parent))
    try:
        from runqlib.store import connect, default_root, lookup, write as transaction
        from runqlib.runtime import change
    finally:
        sys.path.pop(0)
    db=connect(default_root())
    released=[]
    try:
        with transaction(db):
            for seen,c in candidates:
                row=lookup(db,c["attempt"])
                argv=json.loads(row["spec"])["command"]["argv"]
                if (row["id"]!=seen["id"] or row["generation"]!=seen["generation"] or
                    any(row[k] is not None for k in ("started","pid","ticks")) or
                    "--fingerprint" not in argv or argv[argv.index("--fingerprint")+1]!=c["fingerprint"] or
                    (area/"local-work/attempts"/c["attempt"]/"output").exists()):
                    continue
                if row["state"]=="queued":
                    change(db,row["id"],"cancelled",reason,finished=time.time())
                elif row["state"]!="cancelled" or row["reason"]!=reason:
                    continue
                released.append(c["attempt"])
    finally:
        db.close()
    return released


def summary(data, attempts):
    jobs = [j for j in data["jobs"] if (attempts.get(j["job_key"]) or {}).get("job") == LOCAL_CPU]
    limits = data["limits"]
    room = extra_room(data)
    return {"site": LOCAL_CPU, "observed_unix": data["observed_at"], "counts": dict(Counter(j["state"] for j in jobs)),
            "cpu_slots": limits["cpu"], "threads": min(len(os.sched_getaffinity(0)), limits["threads"]),
            "available_threads":room[0],"extra_ram_bytes":room[1],
            "available_ram_bytes": data["available_ram_bytes"], "jobs": [{k:j[k] for k in
            ("id","job_key","state","pid","ticks","started","finished","generation")} for j in jobs]}


def extra_room(data):
    limits=data["limits"]
    threads=min(len(os.sched_getaffinity(0)),limits["threads"])-data["requested_threads"]
    ram=data["available_ram_bytes"]
    if limits["ram"] is not None:
        ram=min(ram,limits["ram"]-data["committed_ram_bytes"])
    for j in data["jobs"]:
        if j["state"]!="queued":
            continue
        req=j["request"]
        # Honor waiting NPU ranks and any previously pinned CPU owner ahead of new manual placements.
        backend="npu" if "npu" in req["allowed"] else "cpu" if j["target"]=="cpu" else None
        if backend:
            threads-=req["threads"][backend]
            ram-=req["ram"][backend]
    return threads,ram


def pin_dependencies(data,claims,moves):
    if data["limits"]["cpu"]<=0:
        return []
    threads,ram=extra_room(data)
    transferred={c["fingerprint"] for c in moves.values()}
    candidates=[]
    for j in data["jobs"]:
        c=claims.get(j["job_key"])
        if (not c or c["job"]!=LOCAL_CPU or c["status"]!="dispatched" or c.get("local_runq_id")!=j["id"]
                or j["state"]!="queued" or j["target"]!="auto" or j["request"]["allowed"]!=["cpu"]):
            continue
        phase=c["row"]["phase"]
        if phase.startswith("b") and c["fingerprint"] not in transferred:
            continue
        # Finish a handoff that already stopped a producer before admitting another fresh dependency.
        candidates.append((c["fingerprint"] not in transferred,phase!="a3",-j["priority"],j["id"],j))
    pinned=[]
    for *_,j in sorted(candidates,key=lambda item:item[:-1]):
        need=j["request"]
        t,b=need["threads"]["cpu"],need["ram"]["cpu"]
        if t>threads or b>ram:
            continue
        reply=subprocess.run([str(RUNQ),"--json","pin",str(j["id"]),"cpu"],capture_output=True,timeout=15)
        if reply.returncode:
            # A race with automatic start preserves the live worker.
            latest=json.loads(subprocess.check_output([str(RUNQ),"--json","show",str(j["id"])],timeout=15))
            current=latest.get("job",latest)
            if current.get("state")=="queued":
                raise RuntimeError("CPU pin failed for "+str(j["id"])+": "+reply.stderr.decode(errors="replace")[-300:])
            continue
        threads-=t
        ram-=b
        pinned.append(j["id"])
    return pinned


def local_claim(ctl, row, existing=None):
    fp = row["fingerprint"]
    num = 1 + sum(c["fingerprint"] == fp for c in ctl.state["attempts"].values())
    attempt = ident(existing or f"r3-{fp}-{num}")
    at = ctl.area / "attempts" / attempt
    envelope = at / "local-dispatch.json"
    if envelope.exists():
        d = read(envelope)
        require(d["attempt"] == attempt and d["fingerprint"] == fp and d["job"] == LOCAL_CPU, "local claim changed")
        plan = json.loads(base64.b64decode(d["runtime_plan_bytes"], validate=True))
    else:
        d, plan = descriptor(ctl.area, row, LOCAL_CPU, attempt, ctl.spec)
        release = Path(__file__).resolve().parent
        d["local_release"] = str(release)
        d["adapter_sha256"] = sha(release.parent / "pilotlab/runtime_migration3.py")
        d["runner_sha256"] = sha(release / "tide_portable.py")
        require(d["backend"] == "cpu", "local execution requires a frozen CPU task")
        write(envelope, d)
    c = reserve_claim(ctl.area, ctl.east, ctl.state, row, d, plan, transport="account-runq")
    require(c["job"] == LOCAL_CPU and c["digest"] == hashlib.sha256(wire(d)).hexdigest(), "local owner differs")
    return c, d


def launch(area, east, claim, d):
    attempt = d["attempt"]
    at = area / "attempts" / attempt
    root = area / "local-work" / "attempts" / attempt
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    require(d["backend"] == "cpu" and d["job"] == LOCAL_CPU and hashlib.sha256(wire(d)).hexdigest() == claim["digest"],
            "invalid CPU dispatch")
    rawplan = base64.b64decode(d["runtime_plan_bytes"], validate=True)
    require(hashlib.sha256(rawplan).hexdigest() == d["runtime_plan_sha256"], "invalid local plan digest")
    path = at / "runtime-plan.json"
    if path.exists():
        require(path.read_bytes() == rawplan, "previously installed CPU plan differs")
    else:
        path.write_bytes(rawplan)
    east.put_bytes(PREFIX + "/dispatch/" + attempt + ".json", wire(d))
    east.put_bytes(PREFIX + "/attempts/" + attempt + "/runtime-plan.json", rawplan)
    east.put_bytes(PREFIX + "/attempts/" + attempt + "/task.json", base64.b64decode(d["task_bytes"], validate=True))
    files = objects_needed(area, d)
    def blob(ref):
        h, size = ref["sha256"], ref["size"]
        require(len(h) == 64 and all(c in "0123456789abcdef" for c in h), "invalid input digest")
        _, original = files[h]
        if original and Path(original).is_file() and sha(original) == h:
            return Path(original)
        path = root / "inputs" / h
        if not path.is_file():
            east.download(object_key(h), path, sha256=h)
        require(path.stat().st_size == size and sha(path) == h, "invalid restored East input")
        return path
    bases = area / ("additional-bases/bases" if d.get("base_manifest") else "payload/bases")
    frozen = hydrate(root, None, d, bases=bases, resolve_blob=blob)
    release = Path(d["local_release"])
    portable = release / "tide_portable.py"
    require(sha(portable) == d["runner_sha256"] and
            sha(release.parent / "pilotlab/runtime_migration3.py") == d["adapter_sha256"], "local release changed")
    threads = str(d["threads"])
    opts = [str(RUNQ), "--json", "submit", "--backend", "cpu", "--key", attempt,
            "--threads", threads, "--ram-mib", str(d["ram_mib"]), "--priority", str(d["priority"]),
            "--env", "OMP_NUM_THREADS="+threads, "--env", "MKL_NUM_THREADS="+threads,
            "--env", "OPENBLAS_NUM_THREADS=1", "--env", "TORCH_DEVICE_BACKEND_AUTOLOAD=0",
            "--env", "PYTHONHASHSEED=0"]
    cmd = [sys.executable, "-B", "-u", str(portable), "worker", "--frozen", str(frozen),
           "--task", d["task"], "--fingerprint", d["fingerprint"], "--output", str(root / "output"),
           "--device", "cpu", "--deadline-unix", str(d["deadline_unix"]), "--runtime-plan", str(at/"runtime-plan.json"),
           "--runtime-plan-sha", d["runtime_plan_sha256"]]
    if d["resume"]:
        cmd.extend(["--resume", str(frozen / "runtime-endpoint.pt"), "--resume-sha", d["resume"]["sha256"]])
    task = read(claim["row"]["path"])
    if task["target_tokens"] > d["start_tokens"]:
        cmd.append("--check-first-save")
    # runq includes its forwarded PATH in the immutable submission. A controller
    # upgrade must replay the environment of this attempt's frozen release.
    env = {**os.environ, "PATH":str(release.parent / "maflow-tool") + ":/usr/local/bin:/usr/bin:/bin"}
    job = subprocess.run([*opts, "--", *cmd], cwd=REPO, env=env, capture_output=True, timeout=60)
    if job.returncode:
        raise RuntimeError("account runq submission: " + (job.stderr or job.stdout).decode(errors="replace")[-500:])
    record = json.loads(job.stdout)
    return {"status":"dispatched", "local_runq_id":record["id"], "submitted":time.time()}


def first_update(area, east, claim, job):
    at = area / "attempts" / claim["attempt"]
    observed = area / "local-work/attempts" / claim["attempt"] / "output/runtime-first-update.json"
    if not observed.exists():
        return None
    p = read(observed)
    d = read(at / "local-dispatch.json")
    task = read(claim["row"]["path"])
    origin = d["start_tokens"] // (task["batch_size"] * task["sequence_length"])
    parent = (d.get("resume") or {}).get("sha256") or task.get("resume_checkpoint_sha256")
    require(p["status"] == "passed" and p["fingerprint"] == claim["fingerprint"] and p["task"] == claim["task"]
            and p["runtime_plan_sha256"] == d["runtime_plan_sha256"] and p["allocation"]["runq_id"] == job["id"]
            and p["allocation"]["name"] == LOCAL_CPU and (p["from_steps"],p["steps"]) == (origin,origin+1)
            and (not parent or p["restored"]["checkpoint_sha256"] == parent) and
            p["checkpoint_load"]["status"] == "exact" and p["checkpoint_load"]["state_sha256"] == p["state_sha256"]
            and all(math.isfinite(p[k]) for k in ("loss","grad_norm")), "invalid local CPU first update")
    dest = at / "first-update.json"
    shutil.copyfile(observed, dest)
    h = sha(dest)
    east.put_file(PREFIX+"/first-updates/"+claim["attempt"]+".json", dest, sha256=h)
    return {"sha256":h,"steps":p["steps"],"from_steps":origin,"runq_id":job["id"],"parent_sha256":parent}


def collect(area, cache, east, claim, job):
    """Archive each product and bind the verified East checkpoint to its native result."""
    a, fp = claim["attempt"], claim["fingerprint"]
    at = area / "attempts" / a
    out = area / "local-work/attempts" / a / "output"
    d = read(at / "local-dispatch.json")
    require(job["job_key"] == a and job["id"] == claim["local_runq_id"] and job["state"] not in LIVE and
            hashlib.sha256(wire(d)).hexdigest() == claim["digest"], "wrong account runq receipt")
    v = read(out / "project-verdict.json")
    r = read(out / "result.json")
    require(r["execution_runtime"]["allocation"]["runq_id"] == job["id"] and
            v["execution_runtime"] == r["execution_runtime"] and v["fingerprint"] == fp and v["task"] == claim["task"],
            "local verdict and runq ownership differ")
    require(v["status"] == "failed" or job["state"] == "completed", "successful scientific verdict lacks queue completion")
    records, results = {}, {}
    for name in ARTIFACTS:
        src = out / name
        if not src.is_file():
            continue
        dest = at / name
        if not dest.exists():
            os.link(src,dest)
        h = sha(dest)
        records[name] = {"sha256":h,"size":dest.stat().st_size}
        east.put_file(PREFIX+"/attempts/"+a+"/"+name, dest, sha256=h)
        results[name] = str(dest)
    blobs = {}
    for name, field in (("checkpoint.pt","checkpoint"),("failure.pt","failure_capture")):
        cp = r.get(field) or {}
        if not cp.get("path"):
            continue
        src = Path(cp["path"]).resolve(strict=True)
        h = sha(src)
        require(src.is_relative_to(out.resolve()) and h == cp["sha256"], "local output digest differs")
        key = object_key(h)
        east.put_file(key, src, sha256=h)
        head = east.stream(key, expected=h)
        require(head["size"] == src.stat().st_size, "East output body length differs")
        records[name] = {"sha256":h,"size":head["size"]}
        blobs[name] = (h,head)
        results[name] = str(cache/h)
    receipt = at / "receipt.json"
    rec = {"schema":"tide-cloud-result/v1","job":LOCAL_CPU,"task":claim["task"],"attempt":a,
           "fingerprint":fp,"descriptor_sha256":claim["digest"],"artifacts":records,"status":v["status"],
           "device":"cpu","started":job["started"],"finished":job["finished"],"runq_id":job["id"],
           "runq_generation":job["generation"],"runq_exit":job["rc"]}
    write(receipt,rec)
    east.put_file(PREFIX+"/attempts/"+a+"/receipt.json", receipt)
    for name,(h,head) in blobs.items():
        loc = at/(name+".location.json")
        if not loc.exists():
            write(loc,{"schema":"tide-cloud-checkpoint/v1","key":object_key(h),"uri":east.uri(object_key(h)),
                       "sha256":h,"verified_sha256":h,"size":head["size"],"path":str(cache/h),
                       "verified_unix":time.time(),"etag":head["etag"],"version":head.get("version"),
                       "producer":{"job":LOCAL_CPU,"attempt":a,"fingerprint":fp,"receipt_sha256":sha(receipt)}})
        east.put_file(PREFIX+"/attempts/"+a+"/"+loc.name,loc)
        write(area/"local-objects"/(h+".json"),read(loc))
    evidence = {"accepted":{},"retries":{}}
    admit_result(claim,evidence,results,rec,receipt,".location.json",d["adapter_sha256"])
    return claim,evidence


def cleanup(area, claim):
    # All blob and measurement receipts have passed admission and state.json is durable.
    root = area/"local-work/attempts"/ident(claim["attempt"])
    for name in ("inputs","frozen","output/checkpoints"):
        p = root/name
        if p.is_dir():
            shutil.rmtree(p)
