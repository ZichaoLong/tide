#!/usr/bin/env python3
"""Exercise the field update and its shared writes across two unrelated container identities."""
import argparse
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import uuid
import zipfile

from check_r4_service import cmd, install_service


def live_checkpoint(root, env, image):
    """Kill one full container after its first save, then resume under a different UID."""
    path = root / "uid-probe.py"
    path.write_text('''import os
from pathlib import Path
import time
from runqlib.container import read_json
from runqlib.shared_io import atomic_json
from runqlib.work_checkpoint_mail import save
from runqlib.work_ledger import Journal
os.umask(0o077)
assert os.environ["RUNQ_SHARED_PUBLIC"] == "1"
j = Journal.for_rank(os.environ["RUNQ_WORKLOAD"], os.environ["RUNQ_TASK"])
s = j.get(os.environ["RUNQ_TASK"])
previous = os.environ.get("RUNQ_RESUME_MANIFEST")
step = 1
if previous:
    manifest = Path(previous)
    meta = read_json(manifest)
    assert meta["step"] == 1 and (manifest.parent/meta["ranks"][0]["sha256"]).read_bytes() == b"step-1"
    step = 2
options = {"mode":"group","local_slots":1} if int(os.environ["TIDE_SITE_REVISION"]) >= 7 else {}
response = save(j,s,0,1,step,writer=lambda stream:stream.write(f"step-{step}".encode()),pin=False,yield_back=False,**options)
assert response["complete"] and (not options or response["timing"]["write"] > 0)
atomic_json(j.path/"permission-check"/f"step-{step}.json",dict(uid=os.getuid(), gid=os.getgid(),generation=s["generation"]))
if step == 1:
    time.sleep(600)
else:
    atomic_json(Path(os.environ["TIDE_SITE_RESULT"]),dict(ok=True))
''')
    path.chmod(0o644)
    sys.path.insert(0,str(root/"current/runq"))
    from runqlib.work_authority import operator_turn
    from runqlib.work_ledger import Journal
    os.environ.update(RUNQ_AUTHORITY_HOME=env["RUNQ_AUTHORITY_HOME"], RUNQ_SHARED_PUBLIC="1")
    state = root/"state"
    def wait_for(check, seconds):
        end=time.monotonic()+seconds
        while time.monotonic()<end:
            result=check()
            if result:
                return result
            time.sleep(.5)
        raise TimeoutError("cross-UID checkpoint did not progress")
    task="cross-uid-cpu"
    with operator_turn(state):
        j=Journal(state)
        impl=json.loads((root/"current/identity.json").read_bytes())["implementation"]
        j.revise(dict(id=task,base=j.revision,add=[dict(id=task,priority=10000,scope=dict(implementation=impl),
                    metadata=dict(result_fields=["ok"]),allow_from_start=True,restart="checkpoint",checkpoint_keep=2,
                    variants=[dict(id="cpu",backend="cpu",threads=1,ram_mib=64,
                            argv=["python3","launch_rank.py","python3","/field/uid-probe.py"])])]))
    rows=[]
    for step,identity in ((1,"1001:1001"),(2,"2002:2002")):
        name="tide-test-uid-"+uuid.uuid4().hex[:12]
        args=["docker","run","--rm","--network=none","--name",name,"--user",identity,"--volume",str(root)+":/field",
              "--env","HOME=/tmp","--env","TMPDIR=/tmp","--env","PATH=/usr/bin:/bin",
              "--env","RUNQ_DISABLE_NPU=1","--env","PYTHONPATH=","--env","RUNQ_PYTHON=/usr/bin/python3",
              "--entrypoint","/usr/bin/python3",image,"-I","-B","-u","/field/job.py","run","--cpu-only"]
        marker=state/"permission-check"/f"step-{step}.json"
        with (root.parent/f"worker-{step}.log").open("w+") as log:
            proc=subprocess.Popen(args,stdout=log,stderr=subprocess.STDOUT)
            try:
                def step_or_exit():
                    if marker.is_file():
                        return json.loads(marker.read_bytes())
                    if proc.poll() is not None:
                        log.seek(0)
                        joins=[p for p in (state/"startup").glob("*.join.log")]
                        details=max(joins,key=lambda f:f.stat().st_mtime).read_text()[-1500:] if joins else ""
                        raise RuntimeError(f"container {step} rc={proc.returncode} {log.read()[-1500:]} {details}")
                    return False
                row=wait_for(step_or_exit,400)
                assert (row["uid"],row["gid"],row["generation"])==(int(identity.split(":")[0]),int(identity.split(":")[1]),step)
                rows.append(row)
                if step==2:
                    wait_for(lambda:j.get(task)["state"]=="accepted",90)
            finally:
                if proc.poll() is None:
                    subprocess.run(["docker","kill",name],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,timeout=30)
                proc.wait(timeout=45)
    return rows


def exercise(a):
    with zipfile.ZipFile(a.installer) as outer, zipfile.ZipFile(io.BytesIO(outer.read("program.pyz"))) as inner:
        revision = json.loads(inner.read("site-release.json"))["revision"]
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder) / "site"
        env = dict(os.environ, RUNQ_AUTHORITY_HOME=str(Path(folder)/"private"), RUNQ_DISABLE_NPU="1")
        cmd(sys.executable, a.previous, "--base", a.base, "--root", root, env=env)
        with install_service(root, env):
            output = cmd(sys.executable, a.installer, "--root", root, env=env)
            if f"installed={revision} running={revision}" not in output:
                raise RuntimeError(output)
            repair = cmd(sys.executable, a.installer, "--root", root, "--repair-permissions", env=env)
            if "错误=0" not in repair:
                raise RuntimeError(repair)
            # Both UIDs must be able to traverse the installed code and the real compact view.
            code = """
import json, os, sys
from pathlib import Path
root = Path('/field')
os.umask(0o077)
os.chdir(root)
sys.path.insert(0,str(root/'current'))
sys.path.insert(0,str(root/'current/runq'))
from install import public_directory
from runqlib.shared_io import atomic_json
from runqlib.work_ledger import stream_shard
from runqlib.store import command_env
assert public_directory(root)
os.environ["RUNQ_SHARED_PUBLIC"] = "1"
assert command_env()["RUNQ_SHARED_PUBLIC"] == "1"
path = root/'state'/'permission-check'
blob = path/'checkpoints/2'
if sys.argv[1] == "create":
    atomic_json(path/'shared.json', {"uid":os.getuid()})
    part=stream_shard(path,0,2,lambda f:f.write(b"real-state"*8192))
    atomic_json(path/'part.json',part)
else:
    assert json.loads((path/'shared.json').read_bytes())['uid'] != os.getuid()
    rec=json.loads((path/'part.json').read_bytes())
    shard=blob/rec["sha256"]
    assert shard.read_bytes() == b"real-state"*8192 and shard.stat().st_mode & 0o777 == 0o666
    atomic_json(path/'shared.json', {"uid":os.getuid()})
    shard.unlink()
    assert path.stat().st_mode & 0o777 == 0o777
print(os.getuid(), os.getgid(), os.getgroups())
"""
            for identity, mode in (("1001:1001", "create"), ("2002:2002", "replace")):
                args = ["docker", "run", "--rm", "--network=none", "--user", identity, "--volume",
                        str(root)+":/field", "--entrypoint", "/usr/bin/python3", a.image]
                cmd(*args, "-I", "-B", "/field/job.py", "status", "--brief")
                observed = cmd(*args, "-I", "-B", "-c", code, mode)
                print(observed.strip(), flush=True)
            assert json.loads((root/"state/permission-check/shared.json").read_bytes())["uid"] == 2002
            assert (Path(folder)/"private").stat().st_mode & 0o777 == 0o700
            cross_uid=live_checkpoint(root, env, a.image)
    print(json.dumps(dict(gid_required=False, repaired_after_upgrade=True, actual_uid_gid=[[1001,1001],[2002,2002]],
                          replaced_foreign_receipt=True, read_unlinked_foreign_shard=True, umask="077", real_cpu_checkpoints=cross_uid, accepted=True)))


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("base","previous","installer"):
        p.add_argument(name,type=Path)
    p.add_argument("--image",default="l00580095-torch2.10-cann9.1-910b-r2-arm64:r2")
    exercise(p.parse_args())
