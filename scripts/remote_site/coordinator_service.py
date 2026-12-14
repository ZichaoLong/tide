"""Install the foreground coordinator command as a persistent systemd user unit."""

import os
from pathlib import Path
import subprocess
import sys
import tempfile


def quoted(arg):
    value = str(arg)
    if any(ord(c) < 32 for c in value):
        raise ValueError("控制字符不能出现在服务路径中")
    return '"' + value.replace('\\', '\\\\').replace('"', '\\"').replace('%', '%%') + '"'


def install(root, state, args):
    from runqlib.container import read_json
    from runqlib.work_authority import authority_files, local_directory

    authority_files(state, enroll=True)
    name = "tide-coordinator-" + read_json(state / "authority/host.json")["batch"][:16] + ".service"
    directory = Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config")) / "systemd/user"
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    cmd = [sys.executable, "-u", root / "job.py", "coordinator"]
    for field in ("state_dir", "checkpoint_dir", "site"):
        value = getattr(args, field)
        if value:
            cmd.extend(["--" + field.replace("_", "-"), value.resolve() if isinstance(value, Path) else value])
    body = "\n".join(["[Unit]", "Description=Tide mounted workload coordinator",
                      "[Service]", 'Environment=' + quoted("RUNQ_AUTHORITY_HOME=" + str(local_directory())),
                      "ExecStart=" + " ".join(quoted(arg).replace("$", "$$") for arg in cmd),
                      "StandardOutput=journal", "StandardError=journal",
                      "Restart=on-failure", "RestartSec=5", "[Install]", "WantedBy=default.target", ""])
    with tempfile.NamedTemporaryFile("w", dir=directory, delete=False) as f:
        f.write(body)
        f.flush()
        os.fsync(f.fileno())
    os.replace(f.name, directory / name)
    subprocess.run(["systemctl", "--user", "daemon-reload"], check=True)
    subprocess.run(["systemctl", "--user", "enable", "--now", name], check=True)
    print(f"服务 {name}，查看日志用 journalctl --user-unit {name} -n 20", flush=True)
