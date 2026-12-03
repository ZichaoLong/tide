"""Start the frozen deployment controller in one local, cooperatively granted four-chip allocation."""
import argparse
import json
import os
from pathlib import Path
import socket
import subprocess
import sys

from r3_window_run import IMAGE_ID, PYTHON, docker, mount, pinned_image


def start(root, bundle, name):
    read_queue = [sys.executable, "-B", str(bundle), "--run-dir", str(root / "runs/r3-ab-v6"), "--list"]
    rows = [json.loads(line) for line in subprocess.check_output(read_queue, text=True).splitlines()]
    if not rows:
        print("本机没有就绪任务。收到目标站新回执后可再启动。")
        return
    if any(w["site"] != "local-npu" for w in rows):
        raise ValueError("the run directory must belong to the local NPU site")
    # Keep four chips through paired development. A later selected formal or held-out
    # confirmation needs only its actual rank count.
    dev = any(w.get("case", "").startswith(("s0-", "s1-")) for w in rows)
    width = 4 if dev else max(w["world"] for w in rows)
    physical = ",".join(str(i) for i in range(width))
    here = Path(__file__).resolve()
    log = str(root / "controller.log")
    stop = " ".join(docker("stop", "--time", "45", name))
    command = ["systemd-run", "--user", "--collect", "--unit=" + name, "--service-type=exec",
               "--slice=background.slice", "--property=KillMode=control-group", "--property=TimeoutStopSec=75",
               "--property=ExecStop=-" + stop, "--property=StandardOutput=append:" + log,
               "--property=StandardError=append:" + log, sys.executable, "-B", str(here.with_name("run_on_free_npu.py")),
               "--job-id", name, "--project", "tide-learning-lab", "--priority", "0", "--candidate-ids", physical,
               "--npu-count", str(width), "--state-file", str(root / "allocation.json"),
               "--", sys.executable, "-B", str(here), str(root), str(bundle), "--container", name]
    subprocess.run(command, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--container", default="tide-r3-local-npu-03")
    parser.add_argument("--start", action="store_true", help="按本机就绪工作申请设备并启动持久会话")
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    bundle = args.bundle.resolve(strict=True)
    if args.start:
        return start(root, bundle, args.container)
    chips = [int(x) for x in os.environ["ASCEND_RT_VISIBLE_DEVICES"].split(",")]
    if sorted(chips) not in ([0], [0, 1], [0, 1, 2, 3]):
        parser.error("expected a contiguous grant within the approved physical chips 0–3")
    pinned_image()
    argv = docker("run", "--rm", "--name", args.container, "--init", "--user", "0:0",
                  "--pid=host", "--ipc=host", "--network=host", "--hostname", socket.gethostname(),
                  "--stop-timeout", "45", "--env", "HOME=/root", "--env", "ASCEND_VISIBLE_DEVICES=" + ",".join(map(str, sorted(chips))),
                  "--env", "PYTHONDONTWRITEBYTECODE=1", "--label", "tide.site=local-npu")
    for name in [*(f"davinci{i}" for i in sorted(chips)), "davinci_manager", "devmm_svm", "hisi_hdc"]:
        argv += mount(Path("/dev") / name, writable=True)
    for name in ("/usr/local/Ascend/driver", "/usr/local/sbin/npu-smi", "/etc/hccn.conf", "/etc/ascend_install.info"):
        if Path(name).exists():
            argv += mount(Path(name))
    for name in ("objects", "releases", "runs"):
        argv += mount((root / name).resolve(strict=True), "/field/" + name, writable=name == "runs")
    argv += mount(bundle, "/field/job.pyz")
    argv += ["--entrypoint", PYTHON, IMAGE_ID, "-B", "-u", "/field/job.pyz", "--run-dir",
             "/field/runs/r3-ab-v6", "--role", "local-npu", "--idle-exit", "90"]
    os.execv(argv[0], argv)


if __name__ == "__main__":
    main()
