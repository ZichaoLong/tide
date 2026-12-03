"""Run an immutable device update beside the original EFS batch using only stdlib."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile
import zipfile


def digest(body):
    return hashlib.sha256(body).hexdigest()


def enter(programs, release, receipt):
    # Ancillary campaign modules and all scientific inputs come from the bound release.
    sys.path[:0] = [str(programs), str(release / "worker"), str(release)]
    controller = runpy.run_path(str(programs / "controller.py"))
    return controller["main"](release=release, programs=programs, runtime_receipt=receipt)


def main():
    entry = Path(sys.argv[0]).resolve()
    if not zipfile.is_zipfile(entry):  # An already authenticated rank or group in this session.
        binding = json.loads((entry.parent / "session.json").read_bytes())
        return enter(entry.parent, Path(binding["base"]), binding["receipt"])
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--results", action="store_true")
    parser.add_argument("--check-dir", type=Path)
    parser.add_argument("--devices", action="store_true")
    parser.add_argument("--guide", action="store_true")
    parser.add_argument("--merge-results", type=Path, nargs=2)
    args, other = parser.parse_known_args()
    if args.guide:
        if len(sys.argv) != 2:
            parser.error("--guide takes no other arguments")
        with zipfile.ZipFile(entry) as bundle:
            guide = bundle.read("FIELD-GUIDE.md")
            if digest(guide) != json.loads(bundle.read("runtime.json"))["files"]["FIELD-GUIDE.md"]:
                raise ValueError("field guide checksum mismatch")
            print(guide.decode(), end="")
        return 0
    if args.devices and other:
        parser.error("--devices uses only --run-dir")
    if args.merge_results:
        if args.run_dir or args.check_dir or args.devices or args.results:
            parser.error("--merge-results takes two site archives and --output FILE")
        merge = argparse.ArgumentParser(description="在本机核验两个完整站点结果并合并")
        merge.add_argument("--output", type=Path, required=True)
        destination = merge.parse_args(other).output
    elif bool(args.run_dir) == bool(args.check_dir) or args.check_dir and not args.results:
        parser.error("use --run-dir, or --results --check-dir for an unpacked result")
    if args.devices and args.results:
        parser.error("--devices and --results are separate operations")
    if not args.merge_results:
        run = args.run_dir.resolve(strict=True) if args.run_dir else args.check_dir.resolve(strict=True) / "run"
        release = run.parents[1] / "releases/r3-efs-v6" if args.run_dir else run.parent / "release"
    with tempfile.TemporaryDirectory(prefix="tide-r3-devices-") as directory:
        programs = Path(directory)
        with zipfile.ZipFile(entry) as bundle:
            spec = json.loads(bundle.read("runtime.json"))
            if (spec["schema"] != "tide-r3-device-runtime/v1" or not args.merge_results and
                    (spec["release"] != digest((release / "release.json").read_bytes())
                     or spec["release"] != json.loads((run / "manifest.json").read_bytes())["release"])):
                raise ValueError("device update, EFS release and run manifest must refer to the same batch")
            for name, expected in spec["files"].items():
                path = Path(name)
                if path.is_absolute() or ".." in path.parts:
                    raise ValueError("invalid device update entry: " + name)
                body = bundle.read(name)
                if digest(body) != expected:
                    raise ValueError("changed device update entry: " + name)
                target = programs / ("job.py" if name == "__main__.py" else path)
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(body)
        if args.merge_results:
            sys.path.insert(0, str(programs))
            from r3_efs.offline import merge_results
            from results import collect
            print(json.dumps(merge_results(args.merge_results, destination, collect), ensure_ascii=False))
            return 0
        receipt = dict(release=spec["release"], base_runq=spec["base_runq"], adapter=spec["adapter"], protocol=spec.get("protocol"),
                       bundle_sha256=digest(entry.read_bytes()), local_npu_model=spec.get("local_npu_model"),
                       target_910b_ops=spec.get("target_910b_ops", False),
                       target_hbm=spec.get("target_hbm", False),
                       original_job_entry="public-job.py" in spec["files"])
        (programs / "session.json").write_text(json.dumps(dict(base=str(release), receipt=receipt)))
        if args.results:
            sys.path[:0] = [str(programs), str(release)]
            sys.argv.remove("--results")
            return runpy.run_path(str(programs / "results.py"))["main"](field_entry=entry)
        if args.devices:
            return subprocess.run(
                [sys.executable, "-B", "-I", str(programs / "tools/runq/launcher.py"),
                 "--root", str(programs / "probe-state"), "--json", "devices"],
                env={**os.environ, "RUNQ_EXECUTOR": "container"},
            ).returncode
        return enter(programs, release, receipt)


if __name__ == "__main__":
    sys.exit(main())
