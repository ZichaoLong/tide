"""Install a verified, standalone host calibration kit without dispatching any work."""

import argparse
import csv
import hashlib
import io
import json
import os
import shlex
import shutil
import sys
import tempfile
from pathlib import Path

from r3_efs.assets import read, sha
from r3_window_objects import install
from r3_window_plan import freeze, immutable, wire

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
DEVICE_UPDATE_TOOLS = ("r3_window_device_update.py", "r3_window_device_entry.py",
                       "vendor/runq-910b1/cloud_devices.py")


def freeze_copy(source, dest, digest):
    if dest.exists():
        if sha(dest) != digest:
            raise ValueError(f"changed frozen file {dest}")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False) as out:
        tmp = Path(out.name)
    try:
        shutil.copy2(source, tmp)
        if sha(tmp) != digest:
            raise ValueError(f"source content changed during freeze: {source}")
        try:
            os.link(tmp, dest)
        except FileExistsError:
            if sha(dest) != digest:
                raise
    finally:
        tmp.unlink(missing_ok=True)


def csv_bytes(rows):
    out = io.StringIO(newline="")
    emit = csv.DictWriter(out, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
    emit.writeheader()
    for row in rows:
        emit.writerow(
            {
                k: json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v
                for k, v in row.items()
            }
        )
    return out.getvalue().encode()


def local_guide():
    return (REPO / "docs/r3-local-window.md").read_bytes().replace(
        b"(r3-target-window.md)", b"(software/docs/r3-target-window.md)"
    )


def update_tools(root):
    """Republish client tools. Live runq processes execute their own immutable files under run/code."""
    from r3_window_cli import kit_lock
    from r3_window_run import SOURCES

    with kit_lock(root, exclusive=True):
        manifest = root / "kit.json"
        kit = read(manifest)
        if kit["schema"] != "tide-window-kit/v1":
            raise ValueError("unexpected host kit schema")
        cfg_path = root / "run/window-state.json"
        if cfg_path.is_file():
            cfg = read(cfg_path)
            if any(sha(root / "run/code" / n) != cfg["source"][n] for n in SOURCES):
                raise ValueError("the active window's frozen workers changed")
        previous = sha(manifest)
        changes = {}
        for name, old in list(kit["files"].items()):
            target = root / name
            if not target.resolve(strict=True).is_relative_to(root):
                raise ValueError("host kit file outside its root")
            current = sha(target)
            if name == "README.md":
                body = local_guide()
            elif name.startswith(("software/scripts/", "software/docs/")):
                body = (REPO / Path(name).relative_to("software")).read_bytes()
            else:
                if current != old:
                    raise ValueError("changed frozen input or entry point: " + name)
                continue
            new = hashlib.sha256(body).hexdigest()
            if current not in (old, new):
                raise ValueError("unexpected edits in installed host kit: " + name)
            if old != new:
                changes[target] = body
                kit["files"][name] = new
        if "software/scripts/r3_window_target.py" in kit["files"]:
            for name in ("r3_window_fork.py", "r3_window_recovery_proof.py", "r3_efs/capacity.py",
                         *DEVICE_UPDATE_TOOLS):
                installed = "software/scripts/" + name
                if installed not in kit["files"]:
                    body = (REPO / "scripts" / name).read_bytes()
                    target = root / installed
                    if target.exists() and target.read_bytes() != body:
                        raise ValueError("different pre-existing kit file: " + name)
                    changes[target] = body
                    kit["files"][installed] = hashlib.sha256(body).hexdigest()
        files = [str(p.relative_to(root)) for p in changes]
        if changes:
            # The manifest is the commit marker. Interrupted updates can repeat with the same source.
            changes[manifest] = wire(kit)
        for dest, data in changes.items():
            dest.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False) as temp:
                path = Path(temp.name)
                try:
                    temp.write(data)
                    temp.flush()
                    os.fchmod(temp.fileno(), dest.stat().st_mode & 0o777 if dest.exists() else 0o600)
                    os.fsync(temp.fileno())
                    os.replace(path, dest)
                    parent = os.open(dest.parent, os.O_DIRECTORY)
                    try:
                        os.fsync(parent)
                    finally:
                        os.close(parent)
                finally:
                    path.unlink(missing_ok=True)
        return dict(previous=previous, kit=sha(manifest), updated=files)


def prepare(source, table, root, source_tar=None, input_list=None):
    if not sys.version_info >= (3, 10):
        raise ValueError("用本仓运行环境的 Python 3.10+ 固定本机入口")
    root.mkdir(exist_ok=True, parents=True, mode=0o700)
    src = root / "source/releases/r3-efs-v5"
    plan = freeze(source, table)
    catalog = read(source / "release.json")
    for name, rec in catalog["files"].items():
        freeze_copy(source / name, src / name, rec["sha256"])
    freeze_copy(source / "release.json", src / "release.json", plan["source_release"])
    immutable(root / "window.json", wire(plan))
    immutable(root / "models.csv", csv_bytes(plan["models"]))
    immutable(root / "tasks.csv", csv_bytes(plan["tasks"]))
    files = [
        HERE / name
        for name in (
            "r3_window_cli.py",
            "r3_window_plan.py",
            "r3_window_run.py",
            "r3_window_worker.py",
            "r3_window_target.py",
            *DEVICE_UPDATE_TOOLS,
            "r3_window_fork.py",
            "r3_window_recovery_proof.py",
            "tide_efs.py",
            "tide_efs_results.py",
            "tide_efs_checkpoints.py",
            "tide_segmented_worker.py",
            "tide_calibration_plan.py",
            "tide_calibration_rules.py",
            "tide_portable.py",
            "tide_worker_profile.py",
        )
    ]
    files += sorted((HERE / "r3_efs").glob("*.py"))
    files += [
        REPO / n
        for n in (
            "docs/r3-target-window.md",
            "docs/r3-local-window.md",
        )
    ]
    kit = {name: sha(root / name) for name in ("window.json", "models.csv", "tasks.csv")}
    for path in files:
        dest = Path("software") / path.relative_to(REPO)
        kit[str(dest)] = sha(path)
        freeze_copy(path, root / dest, kit[str(dest)])
    immutable(root / "README.md", local_guide())
    # Host path is local to this kit; the EFS release always starts via python3 job.py.
    launcher = (
        f'#!/bin/sh\nset -eu\nroot=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd -P)\n'
        f'exec {shlex.quote(str(Path(sys.executable).resolve()))} -B "$root/software/scripts/r3_window_cli.py" --root "$root" "$@"\n'
    )
    immutable(root / "window", launcher.encode())
    (root / "window").chmod(0o700)
    kit.update({n: sha(root / n) for n in ("window", "README.md")})
    if source_tar:
        wanted = set(plan["objects"])
        if input_list:
            wanted.update(row.split()[0] for row in input_list.read_text().splitlines())
        install(source_tar, read(src / "objects.json"), wanted, root / "objects/sha256")
    for h, size in plan["objects"].items():
        body = root / "objects/sha256" / h
        if not body.is_file() or body.stat().st_size != size or sha(body) != h:
            raise ValueError(f"未备齐本机输入 {h}，可用 --source-tar 从原包提取")
    immutable(
        root / "kit.json",
        wire({"schema": "tide-window-kit/v1", "files": kit, "source": plan["source_release"]}),
    )
    return {"root": str(root), "entry": str(root / "window"), "kit": sha(root / "kit.json")}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--from-v5", type=Path)
    p.add_argument("--tasks", type=Path)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--update-tools", action="store_true", help="更新已安装的操作工具，保留活动账本、训练代码和输入")
    p.add_argument("--source-tar", type=Path, help="提取并逐个验证本机数据与权重")
    p.add_argument("--target-inputs", type=Path, help="同次提取目标输入清单")
    a = p.parse_args()
    if a.update_tools:
        if any((a.from_v5, a.tasks, a.source_tar, a.target_inputs)):
            p.error("--update-tools 只需要现有 --root")
        result = update_tools(a.root.resolve(strict=True))
    else:
        if not a.from_v5 or not a.tasks:
            p.error("首次安装需要 --from-v5 和 --tasks")
        result = prepare(a.from_v5.resolve(), a.tasks, a.root.resolve(), a.source_tar, a.target_inputs)
    print(json.dumps(result, ensure_ascii=False))
