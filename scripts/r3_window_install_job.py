"""Activate the offline site and atomically install its plain job.py at the existing EFS entry path."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile


def install(root, run, options):
    package = root / "r3-job-03/runtime.pyz"
    release = root / "releases/r3-efs-v6"
    if run.resolve(strict=True).parents[1] != root:
        raise ValueError("运行目录与待安装入口需属于同一解包根")
    with zipfile.ZipFile(package) as bundle:
        manifest = json.loads(bundle.read("runtime.json"))
        original = bundle.read("base-job.py")
        launcher = bundle.read("public-job.py")
    catalog = (release / "release.json").read_bytes()
    if (hashlib.sha256(catalog).hexdigest() != manifest["release"] or
            hashlib.sha256(original).hexdigest() != json.loads(catalog)["files"]["job.py"]["sha256"] or
            hashlib.sha256(launcher).hexdigest() != manifest["files"]["public-job.py"]):
        raise ValueError("入口与冻结发布不匹配")
    entry = release / "job.py"
    if entry.read_bytes() not in (original, launcher):
        raise ValueError("原路径已有其他版本的 job.py，请保留现场核对")
    # Activation checks the old controller's leases before the public name changes.
    subprocess.run([sys.executable, "-B", str(package), "--run-dir", str(run), "--init", *options], check=True)
    if entry.read_bytes() == original:
        with tempfile.NamedTemporaryFile(dir=release, delete=False) as out:
            staged = Path(out.name)
            try:
                out.write(launcher)
                out.flush()
                os.fchmod(out.fileno(), entry.stat().st_mode & 0o777)
                os.fsync(out.fileno())
                os.replace(staged, entry)
            finally:
                staged.unlink(missing_ok=True)
    print("已启用", entry, flush=True)


def main():
    root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=root / "runs/r3-ab-v6")
    for key in ("state-dir", "checkpoint-dir", "results-dir", "object-dir", "shard", "role"):
        parser.add_argument("--" + key)
    args = vars(parser.parse_args())
    run = args.pop("run_dir")
    options = [word for key, value in args.items() if value is not None for word in ("--" + key.replace("_", "-"), value)]
    install(root, run, options)


if __name__ == "__main__":
    main()
