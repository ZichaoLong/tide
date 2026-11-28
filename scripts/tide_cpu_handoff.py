"""Freeze the Guiyang CPU handoff and stop only its listed attempts after local qualification."""
from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time


def remote(name, cutoff, claimed, executable):
    # Runs on the verified maflow allocation. A queue terminal alone never supplies scientific evidence.
    assert os.environ["MAFLOW_RUN"] == name and os.environ["MAFLOW_WORKER"] == "worker-0"
    native = Path(os.environ["MAFLOW_SHARED"]) / "tide-r3"
    q = json.loads(Path(os.environ["MAFLOW_RUNQ_QUEUE_FILE"]).read_bytes())
    assert Path(q["shared"]) == native / "runq"
    cli = [executable, "--json", "cluster"]
    def run(args):
        return json.loads(subprocess.check_output([*cli, *args], timeout=30))
    status = run(["status","--shared",q["shared"]])
    controls = {c["key"]:c for c in status["controls"]}
    limit = controls.get("tide-r3-local-cpu-handoff-v1")
    if not limit:
        run(["control","--shared",q["shared"],"--worker","0","--key","tide-r3-local-cpu-handoff-v1",
             "--","limits","--cpu","0"])
        return {"holding":True}
    assert limit.get("returncode",limit.get("rc",0)) == 0 and limit.get("ok",True)
    def stop_worker(pid, expected):
        # The Ascend conda build omits Python's pidfd wrappers. Linux also accepts
        # an open /proc/PID directory as the handle for pidfd_send_signal(2).
        with_path = "/proc/%d" % pid
        fd = os.open(with_path, os.O_DIRECTORY | os.O_RDONLY)
        try:
            with open("/proc/self/fd/%d/cmdline" % fd, "rb") as f:
                argv = f.read().split(b"\0")[:-1]
            if argv != [a.encode() for a in expected]:
                return False
            if hasattr(signal, "pidfd_send_signal"):
                signal.pidfd_send_signal(fd, signal.SIGTERM)
            else:
                import ctypes
                if os.uname().machine not in ("aarch64", "x86_64"):
                    raise RuntimeError("unknown pidfd_send_signal syscall ABI")
                libc = ctypes.CDLL(None, use_errno=True)
                if libc.syscall(424, fd, int(signal.SIGTERM), None, 0) == -1:
                    err = ctypes.get_errno()
                    raise OSError(err, os.strerror(err))
            return True
        finally:
            os.close(fd)

    answer = {}
    for j in status["tasks"]:
        key = j["key"]
        if key not in claimed:
            continue
        task, fp = claimed[key]
        root = native/"attempts"/key/"output"
        if j["state"] == "queued" and not j.get("started") and not j.get("pid"):
            answer[key] = run(["cancel","--shared",q["shared"],key])
        elif cutoff and j["state"] == "running" and j.get("backend") == "cpu":
            heart = root/"heartbeat.json"
            if not heart.is_file():
                continue
            hb = json.loads(heart.read_bytes())
            assert hb["task_id"] == task
            if hb["status"] in ("saving_checkpoint","finished","completed"):
                continue
            # A fresh A1 also has a preservable state before the first update.
            # The controller archives that state's native checkpoint and accounts
            # for every initial-evaluation token before submitting its successor.
            if not cutoff.get(key) and hb["status"] not in ("initial_checks","training"):
                continue
            pid = hb["pid"]
            try:
                with open("/proc/%d/cmdline"%pid,"rb") as f:
                    args = [part.decode() for part in f.read().split(b"\0") if part]
                if not args:continue
                assert args[args.index("--task")+1] == task and args[args.index("--fingerprint")+1] == fp
                assert args[args.index("--device")+1] == "cpu" and Path(args[args.index("--output")+1]) == root
                if stop_worker(pid, args):
                    answer[key] = {"requested":"save_and_exit","pid":pid,"step":hb["steps"],"tokens":hb["tokens"]}
            except (FileNotFoundError,ProcessLookupError):
                pass
    return answer


def prepare(area):
    from tide_cloud_allocation import PREFIX, Store, wire
    from tide_cloud_dispatch import object_key, original_size
    from tide_portable import read, require, write
    state, stat = read(area/"state.json"),read(area/"status.json")
    east = Store.named("east")
    path = area/"cpu-handoff/plan.json"
    if path.is_file():
        plan=read(path)
    else:
        def entry(c):
            r = c["row"]
            task=read(r["path"])
            parent = r.get("resume") or {}
            h = parent.get("sha256") or task.get("resume_checkpoint_sha256")
            original = None
            if h:
                size = parent.get("size") or original_size(area,task["resume_checkpoint"],h)
                proof = area.parent/"storage/receipts/east"/(h+".json")
                head=east.head(object_key(h))
                if head and head["size"] == size:
                    saved = read(proof) if proof.exists() else {}
                    if saved.get("sha256") != h or saved.get("etag") != head["etag"]:
                        head=east.stream(object_key(h),expected=h)
                    original={"sha256":h,"size":size,"key":object_key(h),"etag":head["etag"],
                              "origin":"same_task_interruption" if parent else "stage_parent"}
            return c["attempt"], dict(job=c["job"],task=c["task"],fingerprint=c["fingerprint"],east_checkpoint=original)
        claims=[c for c in state["attempts"].values() if c["backend"]=="cpu" and c["job"] in stat["nodes"]
                and c["status"] in ("claimed","awaiting_submission","dispatched")]
        with ThreadPoolExecutor(max_workers=8) as ex:
            plan={"schema":"tide-r3-local-cpu-handoff/v1","created":time.time(),"project":state["project"],
                  "production_sha256":state["production_sha256"],"attempts":dict(ex.map(entry,claims))}
        east.put_bytes(PREFIX+"/control/cpu-handoff.json",wire(plan))
        write(path,plan)
    require(plan["production_sha256"] == state["production_sha256"],"handoff belongs to different production run")
    return plan


def apply(area, plan, *, running):
    from tide_cloud_allocation import MAFLOW
    from tide_portable import read, write
    import inspect
    stat = read(area/"status.json"); state=read(area/"state.json")
    for name,n in stat["nodes"].items():
        jobs={k:[v["task"],v["fingerprint"]] for k,v in plan["attempts"].items() if v["job"]==name and
              state["attempts"][k]["status"] in ("claimed","awaiting_submission","dispatched")}
        if not n["ready"] or not jobs:continue
        scope=({k:bool(plan["attempts"][k]["east_checkpoint"]) for k in jobs} if running else {})
        code = ("import json,os,signal,subprocess,sys\nfrom pathlib import Path\n"+inspect.getsource(remote)+
                "\nprint(json.dumps(remote(sys.argv[1],json.loads(sys.argv[2]),json.loads(sys.argv[3]),os.environ['MAFLOW_RUNQ'])))")
        proc=subprocess.run([sys.executable,str(MAFLOW),"job","exec","guiyang/"+n["id"],"--","python3","-c",
                             code,name,json.dumps(scope),json.dumps(jobs)],capture_output=True,timeout=150)
        if proc.returncode:
            raise RuntimeError("CPU handoff on "+name+": "+proc.stderr.decode(errors="replace")[-500:])
        values=json.loads(proc.stdout)
        recorded=area/"cpu-handoff"/(name+"-signals.json")
        signals=read(recorded) if recorded.exists() else {}
        for key,v in values.items():
            if isinstance(v,dict) and v.get("requested") == "save_and_exit":
                signals.setdefault(key,{**v,"at":time.time()})
        if signals:
            write(recorded,signals)
        write(area/"cpu-handoff"/(name+"-last-action.json"),{"at":time.time(),"actions":values})
        print(name,len(values),"CPU handoff actions",flush=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--control",type=Path,required=True)
    parser.add_argument("--stop",choices=["queued","all"])
    args=parser.parse_args()
    plan=prepare(args.control.resolve())
    if args.stop:apply(args.control.resolve(),plan,running=args.stop=="all")
    else:print(len(plan["attempts"]), "frozen CPU handoff attempts")
