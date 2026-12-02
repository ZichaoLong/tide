"""Operate the prepared local calibration window and build a single EFS handoff."""

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

from r3_efs.assets import read, sha
from r3_window_plan import summary


def paths(root):
    return (
        root / "software/scripts",
        root / "source/releases/r3-efs-v5",
        root / "objects/sha256",
        root / "run",
    )


def verify(root, *, check_weights=False):
    bundle = read(root / "kit.json")
    _, release, objects, _ = paths(root)
    for name, digest in bundle["files"].items():
        if sha(root / name) != digest:
            raise ValueError(f"本机冻结文件已变化 {name}")
    plan = read(root / "window.json")
    catalog = read(release / "release.json")
    if sha(release / "release.json") != plan["source_release"]:
        raise ValueError("源发布与窗口绑定不一致")
    # The source release contains all training modules and the original audit proofs.
    for name, rec in catalog["files"].items():
        p = release / name
        if not p.is_file() or p.stat().st_size != rec["size"] or sha(p) != rec["sha256"]:
            raise ValueError(f"源发布文件不符合清单 {name}")
    for h, size in plan["objects"].items():
        p = objects / h
        if not p.is_file() or p.stat().st_size != size or check_weights and sha(p) != h:
            raise ValueError(f"窗口输入不完整 {h}")
    return {
        "kit": sha(root / "kit.json"),
        "source_release": plan["source_release"],
        "window": sha(root / "window.json"),
        "files": len(catalog["files"]),
        "objects": len(plan["objects"]),
        "object_bytes": sum(plan["objects"].values()),
        "object_sha256_readback": check_weights,
    }


def pack(root, *, baseline, archive):
    scripts, release, objects, run = paths(root)
    verify(root)
    args = [
        sys.executable,
        "-B",
        str(scripts / "r3_window_target.py"),
        "build",
        "--from-v5",
        str(release),
        "--window-plan",
        str(root / "window.json"),
        "--object-dir",
        str(objects),
    ]
    if not baseline:
        if not (run / "window-state.json").is_file() or sha(run / "window.json") != sha(root / "window.json"):
            raise ValueError("尚无本机窗口账本。可用 pack --baseline 取初始目标包")
        args += ["--evidence", str(run)]
    # Only add immutable release inputs to the transport. A second export of an
    # evolving window gets a new identity, leaving any in-use target release intact.
    location = root / "exports"
    location.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=location, prefix=".build-") as tmp:
        stage = Path(tmp) / "target"
        out = subprocess.run([*args, "--output", str(stage)], check=True, stdout=subprocess.PIPE, text=True)
        record = json.loads(out.stdout)
        identity = record["release"]
        destination = location / identity
        if destination.exists():
            if sha(destination / "releases/r3-efs-v6/release.json") != identity:
                raise ValueError("已构建目标发布身份冲突")
        else:
            stage.rename(destination)
    archive = archive or location / ("tide-r3-efs-v6-" + identity[:12] + ".tar")
    receipt = subprocess.check_output(
        [
            sys.executable,
            "-B",
            str(scripts / "r3_window_target.py"),
            "pack",
            "--root",
            str(destination),
            "--archive",
            str(archive),
        ],
        text=True,
    )
    return {**record, "root": str(destination), **json.loads(receipt)}


def main():
    parser = argparse.ArgumentParser(description="R3 本机有限校准与目标 EFS 交接")
    parser.add_argument("--root", type=Path, required=True, help=argparse.SUPPRESS)
    ops = parser.add_subparsers(dest="action", required=True)
    ops.add_parser("plan", help="查看 25 个主体的工作量、窗口工期和清单位置")
    ops.add_parser("verify", help="从磁盘逐一校验冻结源码、数据、窗口权重与镜像身份")
    start = ops.add_parser("start", help="在明确获准的八颗 Device 上开跑或恢复同一窗口")
    start.add_argument("--devices", required=True, metavar="ID,ID,…")
    start.add_argument("--include-optional", action="store_true", help="连同 D128 深测一起补位")
    start.add_argument("--max-hours", type=float, metavar="小时", help="首次启动时可选的硬时限，默认运行至所选任务收尾")
    ops.add_parser("status", help="查看逐项完成、失败、资源和实测工期")
    ops.add_parser("stop", help="暂停本批并保留可恢复的检查点")
    ops.add_parser("optional", help="热调 D128 深测").add_argument("value", choices=("on", "off"))
    ops.add_parser("anchor", help="明确选择一条延长计时起点及其前件").add_argument("task")
    ops.add_parser("retry", help="重试一个已修复或可重试的失败项").add_argument("task")
    transport = ops.add_parser("pack", help="冻结当前可移交成果和全部目标输入为一个 tar")
    transport.add_argument("--baseline", action="store_true", help="只用开窗前的输入生成可运行的目标包")
    transport.add_argument("--output", type=Path, help="指定输出 .tar，默认按内容标识命名")
    args = parser.parse_args()
    root = args.root.expanduser().resolve()
    scripts, release, objects, run = paths(root)
    plan = read(root / "window.json")
    if args.action == "plan":
        return {
            **summary(plan),
            "models_csv": str(root / "models.csv"),
            "tasks_csv": str(root / "tasks.csv"),
            "manifest": str(root / "window.json"),
        }
    if args.action == "verify":
        from r3_window_run import pinned_image, storage

        return {**verify(root, check_weights=True), "image_config": pinned_image(), "storage": storage(root)}
    if args.action == "status" and not (run / "window-state.json").exists():
        return dict(
            state="prepared",
            started=None,
            deadline=None,
            stop_condition=plan["stop_condition"],
            accepted=0,
            devices=[],
            primary_tasks=summary(plan)["tiers"]["primary"]["tasks"],
        )
    if args.action == "pack":
        return pack(
            root, baseline=args.baseline, archive=args.output.expanduser().resolve() if args.output else None
        )
    cmd = [sys.executable, "-B", str(scripts / "r3_window_run.py"), args.action, "--run-dir", str(run)]
    if args.action == "start":
        # Re-read the local 5.4 GiB once per explicit start, before any reservation or timer.
        verify(root, check_weights=True)
        cmd += [
            "--plan",
            str(root / "window.json"),
            "--release",
            str(release),
            "--objects",
            str(objects),
            "--devices",
            args.devices,
        ]
        if args.include_optional:
            cmd.append("--include-optional")
        if args.max_hours is not None:
            cmd += ["--max-hours", str(args.max_hours)]
    elif args.action == "optional":
        cmd.append(args.value)
    elif args.action in ("anchor", "retry"):
        cmd.append(args.task)
    subprocess.run(cmd, check=True)


if __name__ == "__main__":
    try:
        info = main()
        if info is not None:
            print(json.dumps(info, ensure_ascii=False, indent=2))
    except (ValueError, OSError, RuntimeError, subprocess.SubprocessError) as error:
        sys.exit(str(error))
