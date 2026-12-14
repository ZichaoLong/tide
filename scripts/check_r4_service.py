#!/usr/bin/env python3
"""Exercise the shipped service helper against isolated, real user units on the development host."""
import argparse
from contextlib import contextmanager, ExitStack
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import time

SCRIPTS = Path(__file__).resolve().parent


def cmd(*args, env=None, cwd=None, ok=True):
    out = subprocess.run([str(x) for x in args], capture_output=True, text=True, env=env, cwd=cwd, timeout=600)
    if (out.returncode == 0) != ok:
        raise AssertionError(f"{args[0]} rc={out.returncode}\n{out.stdout[-1500:]}\n{out.stderr[-1500:]}")
    return out.stdout + out.stderr


def unit_name(root):
    batch = json.loads((root / "state/authority/host.json").read_bytes())["batch"]
    return "tide-coordinator-" + batch[:16] + ".service"


@contextmanager
def install_service(root, env):
    cmd(sys.executable, root/"job.py", "coordinator", "--install-service", env=env)
    unit = unit_name(root)
    fragment = Path(cmd("systemctl", "--user", "show", unit, "-p", "FragmentPath", "--value").strip())
    try:
        until = time.monotonic() + 180
        while not (root/"state/authority/status.json").exists():
            if time.monotonic() > until:
                raise RuntimeError("no coordinator pulse")
            time.sleep(.25)
        yield unit
    finally:
        if fragment.exists():
            cmd("systemctl", "--user", "disable", "--now", unit)
            fragment.unlink()
        cmd("systemctl", "--user", "daemon-reload")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "previous", "incoming", "runtime", "mini"):
        parser.add_argument(name, type=Path)
    a = parser.parse_args()
    mini = a.mini/"new-mount"
    with tempfile.TemporaryDirectory() as work, ExitStack() as stack:
        tmp = Path(work)
        root = tmp/"unit with spaces"
        env = dict(os.environ, RUNQ_AUTHORITY_HOME=str(tmp/"host"))
        cmd(sys.executable, a.previous, "--base", a.base, "--root", root, env=env)
        unit = stack.enter_context(install_service(root, env))
        delivery = tempfile.TemporaryDirectory(dir=tmp)
        stack.callback(delivery.cleanup)
        archive = Path(delivery.name)/"tide-r4-003.tar.gz"
        shutil.copyfile(a.incoming.parent/archive.name, archive)
        cmd("tar", "-xzf", archive.name, cwd=archive.parent)
        unpacked = archive.parent/"tide-r4-003"
        cmd("sha256sum", "-c", "SHA256SUMS", cwd=unpacked)
        incoming = unpacked/a.incoming.name
        assert incoming.read_bytes() == a.incoming.read_bytes()
        helper = unpacked/"tide-service.py"
        until = time.monotonic() + 30
        while True:
            logs = cmd(sys.executable, helper, "logs", "--once", "--root", root)
            if "READY coordinator rev=2" in logs:
                break
            if time.monotonic() > until:
                raise AssertionError("002 journal: " + logs[-2000:])
            time.sleep(.25)
        oldpid = int(cmd("systemctl", "--user", "show", unit, "-p", "MainPID", "--value"))
        # Kill the actual management process just after stopping 002. Repeating the normal
        # operation must recover without editing anything on the volume or reinstalling the unit.
        interrupt = """
import os,runpy,signal,sys
m=runpy.run_path(sys.argv[1])
control=m["ctl"]
def cut(*args, **kw):
    result=control(*args, **kw)
    if args[0]=="stop":
        os.kill(os.getpid(),signal.SIGKILL)
    return result
m["upgrade"].__globals__["ctl"]=cut
sys.argv=sys.argv[1:]
m["main"]()
"""
        cmd(sys.executable, "-c", interrupt, helper, "upgrade", "--root", root, incoming, ok=False)
        assert not int(cmd("systemctl", "--user", "show", unit, "-p", "MainPID", "--value"))
        assert "READY coordinator rev=3" in cmd(sys.executable, helper.name, "upgrade", "--root", root, incoming.name, cwd=unpacked)
        def pid():
            return int(cmd("systemctl", "--user", "show", unit, "-p", "MainPID", "--value"))
        newpid = pid()
        assert oldpid != newpid
        assert "running=3" in cmd(sys.executable, helper, "status", "--root", root)
        cmd(sys.executable, helper, "upgrade", "--root", root, incoming)
        assert pid() == newpid
        cmd("install", "-m", "0755", helper, root/"tide-service.py")
        cmd("install", "-m", "0644", unpacked/"003开跑.md", root/"开跑.md")
        delivery.cleanup()
        helper = root/"tide-service.py"
        assert not archive.exists() and not unpacked.exists() and (root/"开跑.md").is_file()
        assert "running=3" in cmd(sys.executable, helper.name, "status", "--root", ".", cwd=root)
        assert "1114" in cmd(sys.executable, "job.py", "status", "--brief", cwd=root)
        os.kill(newpid, signal.SIGKILL)
        until = time.monotonic() + 90
        while not (pid() and pid() != newpid and "running=3" in cmd(sys.executable, helper, "status", "--root", root)):
            if time.monotonic() > until:
                raise AssertionError("systemd restart did not recover")
            time.sleep(.5)
        assert "READY coordinator rev=3" in cmd(sys.executable, helper.name, "logs", "--once", "--root", ".", cwd=root)
        cmd(sys.executable, helper, "finish", "--root", root, "--output", tmp/"premature.json.gz", ok=False)
        assert "running=3" in cmd(sys.executable, helper, "status", "--root", root)
        # Reuse the sealed CPU fixture made by check_r4_release rather than fabricate a final record.
        mini_env = dict(env, RUNQ_AUTHORITY_HOME=str(a.mini/"private-host"))
        cmd(sys.executable, SCRIPTS/"pack_site.py", "--compatible-with", a.mini/"package/site-update-001.pyz",
            "--runq-manifest", a.runtime, "--project", a.mini/"app", "--output", tmp, "--revision", 3)
        second = stack.enter_context(install_service(mini, mini_env))
        assert second != unit
        assert "--root" in cmd(sys.executable, helper, "status", ok=False)
        cmd(sys.executable, helper, "upgrade", "--root", mini, tmp/"site-update-003.pyz")
        cmd("install", "-m", "0755", helper, mini/helper.name)
        output = mini/"r4-final.json.gz"
        assert "FINISHED" in cmd(sys.executable, helper.name, "finish", "--root", ".", "--output", output.name, cwd=mini)
        cmd(sys.executable, helper.name, "finish", "--root", ".", "--output", output.name, cwd=mini)
        assert "running=3" in cmd(sys.executable, helper, "status", "--root", root)
        print(json.dumps(dict(old=2, new=3, cold_upgrade=True, repeated_upgrade_same_pid=True,
                              journal=True, interrupted_upgrade_recovered=True, killed_and_restarted=True, premature_seal_rejected=True,
                              removed_delivery=True, two_batches=True, final_bytes=output.stat().st_size, repeated_finish=True)))


if __name__ == "__main__":
    main()
