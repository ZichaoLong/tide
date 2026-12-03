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
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--devices", action="store_true")
    args, other = parser.parse_known_args()
    if args.devices and other:
        parser.error("--devices uses only --run-dir")
    run = args.run_dir.resolve(strict=True)
    release = run.parents[1] / "releases/r3-efs-v6"
    with tempfile.TemporaryDirectory(prefix="tide-r3-devices-") as directory:
        programs = Path(directory)
        with zipfile.ZipFile(entry) as bundle:
            spec = json.loads(bundle.read("runtime.json"))
            if (spec["schema"] != "tide-r3-device-runtime/v1"
                    or spec["release"] != digest((release / "release.json").read_bytes())
                    or spec["release"] != json.loads((run / "manifest.json").read_bytes())["release"]):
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
        receipt = dict(release=spec["release"], base_runq=spec["base_runq"], adapter=spec["adapter"],
                       bundle_sha256=digest(entry.read_bytes()))
        (programs / "session.json").write_text(json.dumps(dict(base=str(release), receipt=receipt)))
        if args.devices:
            return subprocess.run(
                [sys.executable, "-B", "-I", str(programs / "tools/runq/launcher.py"),
                 "--root", str(programs / "probe-state"), "--json", "devices"],
                env={**os.environ, "RUNQ_EXECUTOR": "container"},
            ).returncode
        return enter(programs, release, receipt)


if __name__ == "__main__":
    sys.exit(main())
