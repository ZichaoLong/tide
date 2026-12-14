#!/usr/bin/env python3
"""Exercise the field update and its shared writes across two unrelated container identities."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from check_r4_service import cmd, install_service


def exercise(a):
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder) / "site"
        env = dict(os.environ, RUNQ_AUTHORITY_HOME=str(Path(folder)/"private"), RUNQ_DISABLE_NPU="1")
        cmd(sys.executable, a.previous, "--base", a.base, "--root", root, env=env)
        with install_service(root, env):
            output = cmd(sys.executable, a.installer, "--root", root, env=env)
            if "installed=6 running=6" not in output:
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
    print(json.dumps(dict(gid_required=False, repaired_after_upgrade=True, actual_uid_gid=[[1001,1001],[2002,2002]],
                          replaced_foreign_receipt=True, read_unlinked_foreign_shard=True, umask="077")))


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("base","previous","installer"):
        p.add_argument(name,type=Path)
    p.add_argument("--image",default="l00580095-torch2.10-cann9.1-910b-r2-arm64:r2")
    exercise(p.parse_args())
