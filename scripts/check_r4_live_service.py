#!/usr/bin/env python3
"""Exercise the actual field installer with a live 003 CPU rank on a disposable copy of R4."""
import argparse
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import zipfile

from check_r4_service import cmd, install_service


def wait(check, timeout=160):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        value = check()
        if value:
            return value
        time.sleep(.25)
    raise RuntimeError("live service test timed out: " + check.__name__)


def main(a):
    with zipfile.ZipFile(a.previous) as old_zip, zipfile.ZipFile(a.installer) as delivery:
        old_revision = json.loads(old_zip.read("site-release.json"))["revision"]
        with zipfile.ZipFile(io.BytesIO(delivery.read("program.pyz"))) as new_zip:
            revision = json.loads(new_zip.read("site-release.json"))["revision"]
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        root = tmp / "site"
        os.environ["RUNQ_AUTHORITY_HOME"] = str(tmp / "identity")
        env = dict(os.environ, RUNQ_DISABLE_NPU="1")
        cmd(sys.executable, a.previous, "--base", a.base, "--root", root, env=env)
        state = root / "state"
        old = (root / "current").resolve()
        sys.path.insert(0, str(old / "runq"))
        from runqlib.container import read_json
        from runqlib.shared_io import atomic_json
        from runqlib.work_authority import operator_turn
        from runqlib.work_ledger import Journal
        payload = tmp / "cpu.py"
        payload.write_text('''import os, time
from pathlib import Path
from runqlib.container import read_json
from runqlib.shared_io import atomic_json
from runqlib.work_checkpoint_mail import save
from runqlib.work_ledger import Journal
key = os.environ["RUNQ_TASK"]
j = Journal.for_rank(Path(os.environ["RUNQ_WORKLOAD"]), key)
claim = j.get(key)
for step in (1, 2):
    if step == 2:
        until = time.monotonic() + 180
        while not Path(__file__).with_name("resume").exists():
            if time.monotonic() >= until:
                raise TimeoutError("fixture waiting for coordinator upgrade")
            time.sleep(.1)
    response = save(j, claim, 0, 1, step, writer=lambda f: f.write(b"field CPU checkpoint"), pin=False, yield_back=False)
    assert response["complete"]
    atomic_json(Path(__file__).with_name(f"step-{step}.json"), dict(pid=os.getpid(), generation=claim["generation"]))
atomic_json(Path(os.environ["TIDE_SITE_RESULT"]), dict(ok=True))
''')
        task = "live-cpu-upgrade"
        with install_service(root, env) as unit:
            with operator_turn(state):
                j = Journal(state)
                implementation = read_json(old / "identity.json")["implementation"]
                j.revise(dict(id="fixture-only", base=j.revision, add=[dict(id=task, priority=10000,
                    scope=dict(implementation=implementation), metadata=dict(result_fields=["ok"]),
                    variants=[dict(id="cpu", backend="cpu", threads=1, ram_mib=64,
                          argv=["python3", "launch_rank.py", sys.executable, str(payload)])])]))
            worker = subprocess.Popen([sys.executable, "-u", root/"job.py", "run", "--cpu-only"],
                                      env=env, stdout=subprocess.DEVNULL, start_new_session=True)
            owner = None
            try:
                first = wait(lambda: read_json(tmp / "step-1.json"))
                head = j.get(task)
                owner = head["owner"]
                before = read_json(state / "authority/status.json")
                ready = cmd(sys.executable, a.installer, "--root", root, env=env)
                assert f"READY coordinator rev={revision}" in ready and f"installed={revision} running={revision}" in ready
                after = read_json(state / "authority/status.json")
                assert after["pid"] != before["pid"] and after["epoch"] != before["epoch"]
                assert worker.poll() is None
                (tmp / "resume").touch()
                second = wait(lambda: read_json(tmp / "step-2.json"))
                assert first == second and second["generation"] == 1
                wait(lambda: j.get(task)["state"] == "accepted")
                for step in (1, 2):
                    assert (j.attempt(head) / "checkpoints" / str(step) / "complete.json").is_file()
                assert read_json(j.attempt(head)/"site-program.json")["revision"] == old_revision
                cmd(sys.executable, a.installer, "--root", root, env=env)
                assert read_json(state / "authority/status.json")["pid"] == after["pid"]
                status = cmd(sys.executable, root/"tide-service.py", "status", "--root", root)
                assert f"installed={revision} running={revision}" in status
                if revision >= 5:
                    assert "本次累计开工=" in status and "退回待收尾=" in status
            finally:
                # The only worker and unit in this fixture belong to this temporary batch.
                for path in (state / "authority/workers").glob("*.json"):
                    atomic_json(state/"drain"/path.name, dict(drain=True))
                (tmp / "resume").touch(exist_ok=True)
                try:
                    worker.wait(timeout=45)
                except subprocess.TimeoutExpired:
                    worker.terminate()
                    worker.wait(timeout=10)
            assert worker.returncode == 0
            assert read_json(state / "authority/grants" / (owner + ".json")).get("release")
        print(json.dumps(dict(systemd_upgrade=f"{old_revision:03d}->{revision:03d}", same_worker=True, active_rank_revision=old_revision,
                              same_rank_pid=True, generation=1, checkpoint_steps=[1, 2], accepted=True,
                              repeated_install_same_coordinator=True, worker_exited=True, test_unit_removed=True)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "previous", "installer"):
        p.add_argument(name, type=Path)
    main(p.parse_args())
