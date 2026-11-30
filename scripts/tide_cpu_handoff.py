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


def remote(name, cutoff, claimed, executable, closing=False, relocate=False):
    # Runs on the verified maflow allocation. A queue terminal alone never supplies scientific evidence.
    assert os.environ["MAFLOW_RUN"] == name and os.environ["MAFLOW_WORKER"] == "worker-0"
    native = Path(os.environ["MAFLOW_SHARED"]) / "tide-r3"
    q = json.loads(Path(os.environ["MAFLOW_RUNQ_QUEUE_FILE"]).read_bytes())
    assert Path(q["shared"]) == native / "runq"
    cli = [executable, "--json", "cluster"]
    def run(args):
        return json.loads(subprocess.check_output([*cli, *args], timeout=30))
    status = run(["status","--shared",q["shared"]])
    actual = {}
    if not relocate:
        controls = {c["key"]:c for c in status["controls"]}
        hold_key = "tide-r3-allocation-closing-v1" if closing else "tide-r3-local-cpu-handoff-v1"
        limit = controls.get(hold_key)
        if not limit:
            run(["control","--shared",q["shared"],"--worker","0","--key",hold_key,
                 "--","limits","--cpu","0",*(["--cards","0"] if closing else [])])
            return {"holding":True}
        assert limit.get("ok") is True
        local_root = Path(os.environ["MAFLOW_WORK"])/"tide-runq-state"
        local = json.loads(subprocess.check_output([executable,"--json","--root",str(local_root),"status"],timeout=30))
        assert local["limits"]["cpu"] == 0 and (not closing or local["limits"]["cards"] == 0)
        actual = {j["job_key"]:j for j in local["jobs"]}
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
        task, fp, backend = claimed[key]
        root = native/"attempts"/key/"output"
        if not relocate and j["state"] == "queued" and not j.get("started") and not j.get("pid"):
            live = actual.get(key)
            if live and (live["state"] != "queued" or live.get("started") or live.get("pid")):
                continue
            answer[key] = run(["cancel","--shared",q["shared"],key])
        elif cutoff and j["state"] == "running" and j.get("backend") == backend and (closing or relocate or backend == "cpu"):
            heart = root/"heartbeat.json"
            if not heart.is_file():
                continue
            hb = json.loads(heart.read_bytes())
            assert hb["task_id"] == task
            if hb.get("tokens",0) and hb["tokens"] >= hb["target_tokens"]:
                continue
            if hb["status"] in ("saving_checkpoint","finished","completed"):
                continue
            # A fresh A1 can restart from its seed. Preserve the native count of
            # partially read validation tokens even when its optimizer never ran.
            if (closing or relocate) and (hb["status"] != "training" or hb["steps"] <= 0):
                continue
            if relocate:
                previous = json.loads((root/"checkpoint.json").read_bytes())["current"]
                path = Path(previous["path"])
                if (not 0 < previous["steps"] <= hb["steps"] or path.parent != root/"checkpoints"
                        or path.stat().st_size != previous["size_bytes"]):
                    continue
            if not cutoff.get(key) and hb["status"] not in ("initial_checks","training"):
                continue
            pid = hb["pid"]
            try:
                with open("/proc/%d/cmdline"%pid,"rb") as f:
                    args = [part.decode() for part in f.read().split(b"\0") if part]
                if not args:continue
                assert args[args.index("--task")+1] == task and args[args.index("--fingerprint")+1] == fp
                assert args[args.index("--device")+1].split(":")[0] == backend and Path(args[args.index("--output")+1]) == root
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


def request_exit(folder, n, jobs, scope, *, closing, relocate=False):
    from tide_cloud_allocation import MAFLOW
    from tide_cloud_submit import pinned_ssh
    from tide_portable import read, write
    import inspect, shlex
    name = n["name"]
    code = ("import json,os,signal,subprocess,sys\nfrom pathlib import Path\n"+inspect.getsource(remote)+
            "\nprint(json.dumps(remote(sys.argv[1],json.loads(sys.argv[2]),json.loads(sys.argv[3]),os.environ['MAFLOW_RUNQ'],sys.argv[4]=='closing',sys.argv[4]=='relocate')))")
    command=["python3","-I","-B","-c",code,name,json.dumps(scope),json.dumps(jobs),
             "relocate" if relocate else "closing" if closing else "cpu"]
    pinned=pinned_ssh(n)
    args=[*pinned,shlex.join(command)] if pinned else [sys.executable,str(MAFLOW),"job","exec","guiyang/"+n["id"],"--",*command]
    proc=subprocess.run(args,capture_output=True,timeout=150)
    if proc.returncode:
        raise RuntimeError("worker handoff on "+name+": "+proc.stderr.decode(errors="replace")[-500:])
    values=json.loads(proc.stdout)
    recorded=folder/(name+"-signals.json")
    signals=read(recorded) if recorded.exists() else {}
    for key,v in values.items():
        if isinstance(v,dict) and v.get("requested") == "save_and_exit":
            signals.setdefault(key,{**v,"at":time.time()})
    if signals:
        write(recorded,signals)
    write(folder/(name+"-last-action.json"),{"at":time.time(),"actions":values})
    print(name,len(values),"handoff actions",flush=True)


def apply(area, plan, *, running):
    from tide_portable import read
    stat = read(area/"status.json")
    state = read(area/"state.json")
    for name,n in stat["nodes"].items():
        jobs = {k:[v["task"],v["fingerprint"],"cpu"] for k,v in plan["attempts"].items() if v["job"] == name and
                state["attempts"][k]["status"] in ("claimed","awaiting_submission","dispatched")}
        if n["ready"] and jobs:
            scope = {k:bool(plan["attempts"][k]["east_checkpoint"]) for k in jobs} if running else {}
            request_exit(area/"cpu-handoff", n, jobs, scope, closing=False)


def relocate(area, target, keys, hbm_mib):
    """Record placement before asking only the named running NPU workers to save."""
    import fcntl
    from tide_cloud_allocation import PREFIX, Store, wire
    from tide_cloud_controller import queue_over_ssh
    from tide_portable import read, require, write
    output=area/'relocations'
    output.mkdir(mode=0o700,exist_ok=True)
    with (output/'operator.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        state, status=read(area/'state.json'),read(area/'status.json')
        destination=status['nodes'][target]
        require(0 <= time.time()-status['observed_unix'] < 180 and destination['ready']
                and destination['name'] not in state.get('expiring_allocations',{}), 'target is not fresh and active')
        queue=queue_over_ssh(target,destination['id'])
        require(queue and not any(r['state']=='queued' and r.get('backend')!='cpu' for r in queue['tasks']),
                'target NPU queue is busy or unavailable')
        free=[chip for w in queue['workers'] if not w.get('sample_error') and w['state']=='serving'
              for c in w['cards'].values() if c.get('process_table_observed') for chip in c['chips'].values()
              if chip['health']=='OK' and not chip['processes'] and chip['total']-chip['used'] >= hbm_mib*2**20]
        require(0 < len(set(keys)) == len(keys) <= len(free), 'insufficient empty destination chips')
        path=output/'plan.json'
        plan=read(path) if path.is_file() else dict(production_sha256=state['production_sha256'],attempts={})
        require(plan['production_sha256']==state['production_sha256'], 'wrong campaign')
        groups={}
        for key in keys:
            c=state['attempts'][key]
            source=c['job']
            require(c['status']=='dispatched' and c['backend']=='npu' and source!=target
                    and c['row']['hbm_mib'] <= hbm_mib <= 65536
                    and any(r['key']==key and r['state']=='running' for r in status['nodes'][source]['queue']['tasks']),
                    'source no longer running or invalid placement')
            entry=dict(fingerprint=c['fingerprint'], source=source, target=target, target_id=destination['id'],hbm_mib=hbm_mib)
            require(plan['attempts'].setdefault(key,entry)==entry,'conflicting checkpoint move')
            groups.setdefault(source,{})[key]=[c['task'],c['fingerprint'],'npu']
        east=Store.named('east')
        object_key=PREFIX+'/control/checkpoint-moves.json'
        body=wire(plan)
        east.put_bytes(object_key,body,overwrite=True)
        require(east.get_bytes(object_key,max_bytes=2**20)==body,'relocation authority readback differs')
        write(path,plan)
        for source,jobs in groups.items():
            request_exit(output,status['nodes'][source],jobs,dict.fromkeys(jobs,True),closing=False,relocate=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--control",type=Path,required=True)
    parser.add_argument("--stop",choices=["queued","all"])
    parser.add_argument("--relocate-to",metavar="ALLOCATION")
    parser.add_argument("--attempt",action="append")
    parser.add_argument("--hbm-mib",type=int)
    args=parser.parse_args()
    if args.relocate_to:
        if args.stop or not args.attempt or not args.hbm_mib:
            parser.error('relocation requires explicit attempts and HBM')
        relocate(args.control.resolve(),args.relocate_to,args.attempt,args.hbm_mib)
    else:
        plan=prepare(args.control.resolve())
        if args.stop:apply(args.control.resolve(),plan,running=args.stop=="all")
        else:print(len(plan["attempts"]), "frozen CPU handoff attempts")
