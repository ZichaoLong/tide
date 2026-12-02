"""Build the portable hybrid R3 release from the audited v4 handoff and a committed runq."""

import argparse
import csv
from collections import Counter
import gzip
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile

TOOLS = Path(__file__).resolve().parents[1]
REPO = TOOLS.parent
sys.path.insert(0, str(TOOLS))
from r3_efs.assets import put, read, sha
from r3_efs.ledger import Ledger, bind
from r3_efs.policy import CPU, DEFAULT, NPU, Policy, initial_owners
from r3_efs.study import Study

V4 = "7880967ed968ebc295d97100d00bf1e7c4db46e2c892d9d07614547c5aba4969"
TABLE = "9286473eeff1e7e0021f418a53f1a0ecd7ab582e43bcd4a1377d6ae6d638471f"


def inventory(folder):
    return {
        str(p.relative_to(folder)): dict(size=p.stat().st_size, sha256=sha(p))
        for p in sorted(folder.rglob("*"))
        if p.is_file() and p != folder / "release.json"
    }


def export(args):
    base = args.from_v4.resolve(strict=True)
    old = read(base / "release.json")
    if sha(base / "release.json") != V4 or sha(args.tasks_csv) != TABLE:
        raise ValueError("unexpected frozen study or task table")
    profiles = read(args.cpu_profiles)
    if profiles.get("source_release") != V4 or profiles.get("schema") != "tide-r3-cpu-profiles/v1":
        raise ValueError("CPU measurements belong to another release")
    ref = read(args.runq_manifest)
    package = args.runq_manifest.parent / Path(ref.get("file") or ref["archive"]).name
    if (
        sha(package) != ref["sha256"]
        or package.stat().st_size != ref["bytes"]
        or ref["commit"] not in package.name
    ):
        raise ValueError("runq archive does not match release manifest")
    dest = args.output.resolve()
    releases = dest / "releases"
    releases.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=releases, prefix=".r3-") as tmp:
        stage = Path(tmp) / "r3-efs-v5"
        study = Study(
            base,
            Path(tmp) / "read-only",
            Path(tmp) / "read-results",
            Ledger(Path(tmp) / "read-only", "export"),
        )
        owners = initial_owners(study, read(base / "planning-rates.json"), profiles)
        for name, rec in old["files"].items():
            src = base / name
            if sha(src) != rec["sha256"] or src.stat().st_size != rec["size"]:
                raise ValueError("frozen input differs: " + name)
            if name.startswith(("r3_efs/", "tools/runq/")):
                continue
            path = stage / name
            path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, path)
        with tarfile.open(package) as tar:
            tar.extractall(stage / "tools", filter="data")
        put(stage / "execution-policy.json", DEFAULT)
        put(stage / "owners.json", owners)
        shutil.copyfile(args.cpu_profiles, stage / "cpu-profiles.json")
        shutil.copyfile(
            REPO / "docs/evidence/r3-hybrid-cpu-npu-selection.json", stage / "cpu-npu-selection.json"
        )
        shutil.copyfile(args.tasks_csv, stage / "baseline-tasks.csv")
        for src, target in (
            ("tide_efs.py", "job.py"),
            ("tide_efs_checkpoints.py", "checkpoints.py"),
            ("tide_efs_results.py", "results.py"),
        ):
            shutil.copyfile(TOOLS / src, stage / target)
        for name in (
            "tide_segmented_worker.py",
            "tide_calibration_node.py",
            "tide_calibration_products.py",
            "tide_worker_profile.py",
            "probe_cpu_npu_handoff.py",
        ):
            shutil.copyfile(TOOLS / name, stage / "worker" / name)
        shutil.copytree(
            TOOLS / "r3_efs",
            stage / "r3_efs",
            ignore=shutil.ignore_patterns("__pycache__", "export.py", "*.pyc"),
        )
        for src, target in (("r3-hybrid.md", "FIELD-GUIDE.md"), ("r3-efs-checkpoints.md", "CHECKPOINTS.md")):
            shutil.copyfile(REPO / "docs" / src, stage / target)
        shutil.copyfile(stage / "FIELD-GUIDE.md", stage / "README.md")
        with args.tasks_csv.open(encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
        if (
            len(rows) != 8886
            or len({r["task"] for r in rows}) != 8886
            or len(owners) != 466
            or sum(r["stage"] == "new_b" for r in rows) != 1398
        ):
            raise ValueError("incomplete hybrid task catalog")
        catalog = dict(
            old,
            schema="tide-r3-efs/v5",
            source_release=V4,
            files=inventory(stage),
            runq={k: ref[k] for k in ("commit", "sha256", "bytes")},
        )
        catalog["runq"]["file"] = package.name
        catalog["summary"] = {**old["summary"], "formal_owners": dict(Counter(owners.values()))}
        put(stage / "release.json", catalog)
        manifest = dict(
            schema="tide-r3-efs-run/v5",
            release=sha(stage / "release.json"),
            production=old["production"],
            deadline=None,
        )
        final = releases / stage.name
        if final.exists():
            if sha(final / "release.json") != manifest["release"]:
                raise FileExistsError(str(final))
        else:
            os.rename(stage, final)
        bind(dest / "runs/r3-ab-v5/manifest.json", manifest)
        if args.archive_dir:
            deliver(dest, base.parents[1], args.archive_dir)
        print(json.dumps({**manifest, "runq": catalog["runq"], **catalog["summary"]}, sort_keys=True))


def exclusive_copy(source, destination):
    if destination.exists():
        if sha(source) != sha(destination):
            raise FileExistsError(destination)
        return
    with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as out:
        temp = Path(out.name)
    try:
        shutil.copyfile(source, temp)
        os.link(temp, destination)
    finally:
        temp.unlink(missing_ok=True)


def deliver(root, v4_root, destination):
    """Assemble a clean, reproducible transport even if root already has live run state."""
    rel = root / "releases/r3-efs-v5"
    run = root / "runs/r3-ab-v5"
    prefix = "tide-r3-efs-v5"
    destination.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root, prefix=".transport-") as tmp:
        stage = Path(tmp)
        study = Study(rel, stage / "state", stage / "results", Ledger(stage / "state", "inventory"))
        policy = Policy(rel, stage / "state")
        owners = read(rel / "owners.json")
        for role in (NPU, CPU):
            hashes = policy.inputs(study, owners, role)
            (stage / f"r3-efs-v5-{role}-inputs.sha256").write_text(
                "".join(f"{h}  objects/sha256/{h}\n" for h in hashes)
            )
        catalog = read(rel / "objects.json")
        for label in ("data", "checkpoints"):
            hashes = sorted(h for h, obj in catalog.items() if ("data" in obj["roles"]) == (label == "data"))
            (stage / f"r3-efs-v5-{label}.sha256").write_text(
                "".join(f"{h}  objects/sha256/{h}\n" for h in hashes)
            )
            if label == "data":
                for h in hashes:
                    body = v4_root / "objects/sha256" / h
                    if body.stat().st_size != catalog[h]["size"] or sha(body) != h:
                        raise ValueError(f"invalid data object {body}")
                    path = stage / "objects/sha256" / h
                    path.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(body, path)
        # Forecast in a pristine run layout. Add only its frozen manifest to the package.
        clean_run = stage / "runs/r3-ab-v5"
        clean_run.mkdir(parents=True)
        shutil.copyfile(run / "manifest.json", clean_run / "manifest.json")
        csv_path = stage / f"{prefix}-tasks.csv"
        json_path = stage / f"{prefix}-tasks.json"
        base_command = [
            sys.executable,
            "-B",
            str(rel / "job.py"),
            "--run-dir",
            str(clean_run),
            "--plan",
            "--chips",
            "16",
            "32",
            "64",
        ]
        scenarios = {
            "forecast": [
                "--compare-candidates",
                "--tasks-csv",
                str(csv_path),
                "--tasks-json",
                str(json_path),
            ],
            "larger-batch-forecast": ["--formal-choice", "largest", "--candidate-speedup", "2"],
        }
        for label, options in scenarios.items():
            with (stage / f"{prefix}-{label}.json").open("x") as stream:
                subprocess.run([*base_command, *options], stdout=stream, check=True)
        shutil.copyfile(rel / "FIELD-GUIDE.md", stage / f"{prefix}-guide.md")
        archive = stage / f"{prefix}-no-checkpoints.tar.gz"
        standalone = sorted(p for p in stage.iterdir() if p.is_file())
        include = [*standalone, clean_run / "manifest.json", *(stage / "objects/sha256").iterdir()]
        entries = [(p, p.relative_to(stage)) for p in include]
        manifest = read(rel / "release.json")
        entries.extend(
            (rel / name, Path("releases/r3-efs-v5") / name) for name in [*manifest["files"], "release.json"]
        )
        with (
            archive.open("xb") as file,
            gzip.GzipFile(filename="", mode="wb", fileobj=file, mtime=0, compresslevel=3) as gz,
        ):
            with tarfile.open(fileobj=gz, mode="w|", format=tarfile.GNU_FORMAT) as tar:
                for source, name in sorted(entries, key=lambda pair: str(pair[1])):
                    header = tarfile.TarInfo(str(name))
                    header.size = source.stat().st_size
                    header.mode = 0o700 if source.stat().st_mode & 0o100 else 0o600
                    with source.open("rb") as stream:
                        tar.addfile(header, stream)
        for item in [*standalone, archive]:
            exclusive_copy(item, destination / item.name)
            if item.suffix != ".sha256":
                digest = stage / (item.name + ".sha256")
                digest.write_text(f"{sha(item)}  {item.name}\n")
                exclusive_copy(digest, destination / digest.name)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--from-v4", type=Path, required=True)
    p.add_argument("--tasks-csv", type=Path, required=True)
    p.add_argument("--cpu-profiles", type=Path, required=True)
    p.add_argument("--runq-manifest", type=Path, required=True, help="package.py 的 JSON 或下游绑定清单")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument(
        "--archive-dir", type=Path, help="生成包含 14 个数据对象的运行包、两站输入清单和逐项工期交付"
    )
    export(p.parse_args())
