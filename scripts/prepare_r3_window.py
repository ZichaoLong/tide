"""Install a verified, standalone host calibration kit without dispatching any work."""

import argparse
import csv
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
    immutable(
        root / "README.md",
        (REPO / "docs/r3-local-window.md")
        .read_bytes()
        .replace(b"(r3-target-window.md)", b"(software/docs/r3-target-window.md)"),
    )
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
    p.add_argument("--from-v5", type=Path, required=True)
    p.add_argument("--tasks", type=Path, required=True)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--source-tar", type=Path, help="提取并逐个验证本机数据与权重")
    p.add_argument("--target-inputs", type=Path, help="同次提取目标输入清单")
    a = p.parse_args()
    print(json.dumps(prepare(a.from_v5.resolve(), a.tasks, a.root.resolve(), a.source_tar, a.target_inputs)))
