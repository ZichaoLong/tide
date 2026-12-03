"""Start the frozen deployment controller in one local, cooperatively granted four-chip allocation."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tarfile
import time

from r3_window_run import IMAGE_ID, PYTHON, docker, mount, pinned_image


def field_command(root, bundle):
    return [sys.executable, "-B", str(bundle), "--run-dir", str(root / "runs/r3-ab-v6")]


def ready_queue(command):
    return [json.loads(line) for line in subprocess.check_output([*command, "--list"], text=True).splitlines()]


def start(root, bundle, name, *, rows=None, wait=False):
    if rows is None:
        rows = ready_queue(field_command(root, bundle))
    if not rows:
        print("本机没有就绪任务，请用 --status 查看已完成、在途和阻塞项。")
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
    command = ["systemd-run", "--user", "--collect", *(["--wait"] if wait else []), "--unit=" + name, "--service-type=exec",
               "--slice=background.slice", "--property=KillMode=control-group", "--property=TimeoutStopSec=75",
               "--property=ExecStop=-" + stop, "--property=StandardOutput=append:" + log,
               "--property=StandardError=append:" + log, sys.executable, "-B", str(here.with_name("run_on_free_npu.py")),
               "--job-id", name, "--project", "tide-learning-lab", "--priority", "0", "--candidate-ids", physical,
               "--npu-count", str(width), "--state-file", str(root / "allocation.json"),
               "--", sys.executable, "-B", str(here), str(root), str(bundle), "--container", name]
    subprocess.run(command, check=True)


def wait_for_unit(name):
    print("等待既有服务自然退出", name, flush=True)
    while True:
        state = subprocess.check_output(["systemctl", "--user", "show", name, "-p", "ActiveState", "--value"], text=True).strip()
        if state in ("inactive", "failed"):
            return
        if state not in ("activating", "active", "reloading", "deactivating", "refreshing", "maintenance"):
            raise RuntimeError(f"无法确认服务状态 {name}: {state}")
        time.sleep(20)


def publish_local_final(command, run, output):
    if output.exists():
        with tarfile.open(output, "r:gz") as archive:
            if archive.extractfile("results/site-final.json").read() != (run / "results/site-final.json").read_bytes():
                raise ValueError("已有终包与本机账本不符")
        with output.open("rb") as stream:
            checksum = hashlib.sha256()
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                checksum.update(block)
        sidecar = output.with_name(output.name + ".sha256")
        if sidecar.read_text().strip() != f"{checksum.hexdigest()}  {output.name}":
            raise ValueError("已有终包摘要不符")
    else:
        subprocess.run([*command, "--results", "--require-site-final", "--output", str(output)], check=True)
    print("本机终包已就绪", output, flush=True)


def handoff(root, bundle, name, previous, output):
    # A previous invocation may have been stopped while its allocation was running.
    for service in (previous, name):
        wait_for_unit(service)
    run = root / "runs/r3-ab-v6"
    command = field_command(root, bundle)
    last_queue = None
    while True:
        init = subprocess.run([*command, "--init", "--role", "local-npu"], capture_output=True, text=True)
        if init.returncode and "旧会话仍在运行" in init.stderr:
            # An abruptly terminated container can leave a fresh heartbeat for one lease.
            time.sleep(20)
            continue
        if init.returncode:
            raise RuntimeError(init.stderr or init.stdout)
        status = json.loads(subprocess.check_output([*command, "--status"], text=True))
        if status["final_published"]:
            return publish_local_final(command, run, output)
        rows = ready_queue(command)
        # A stale generation is not listed as ready. Give the controller its original
        # rank count so its lease observer can recover the last complete checkpoint.
        for task in status["claimed"]:
            case = ""
            width = 1
            if task.startswith("seg/"):
                _, binding, point = task.split("/")
                case = point.split("@")[0]
                spec = root / "releases/r3-efs-v6/specs" / (binding + ".json")
                width = json.loads(spec.read_bytes())["cases"][case]["ranks"]
            rows.append(dict(name=task, case=case, world=width, site="local-npu"))
        queue = sorted(w["name"] for w in rows)
        if status["draining"] or not queue or queue == last_queue:
            raise RuntimeError(f"本机尚未完成，请核对 --status。就绪或待接管 {queue}，阻塞 {status['blocked']}")
        last_queue = queue
        print("按当前就绪任务申请本机物理 Device 0–3", queue, flush=True)
        start(root, bundle, name, rows=rows, wait=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--container", default="tide-r3-local-npu-03")
    parser.add_argument("--start", action="store_true", help="按本机就绪工作申请设备并启动持久会话")
    parser.add_argument("--handoff-from", metavar="UNIT", help="等既有服务自然退出，再独立接续至本站终包")
    parser.add_argument("--output", type=Path, help="本站核验完成后的结果归档")
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    bundle = args.bundle.resolve(strict=True)
    if args.handoff_from:
        if not args.output or args.start or args.handoff_from.removesuffix(".service") == args.container.removesuffix(".service"):
            parser.error("--handoff-from 需要不同的 --container 和终包 --output")
        return handoff(root, bundle, args.container, args.handoff_from, args.output.resolve())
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
             "/field/runs/r3-ab-v6", "--role", "local-npu", "--idle-exit", "300"]
    os.execv(argv[0], argv)


if __name__ == "__main__":
    main()
