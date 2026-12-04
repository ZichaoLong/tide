"""Stable EFS job.py for the c945 cumulative program series (Linux, Python stdlib)."""
import argparse
import errno
import fcntl
import hashlib
import io
import json
import os
from pathlib import Path
import runpy
import sys
import tempfile
import zipfile


FIELD_ROOT = Path("/efs-mi-east4-4/l00580095/tide")
PROGRAM = ".tide-program"
RELEASE = Path("releases/r3-efs-v6")
RUN = Path("runs/r3-ab-v6")


def open_bundle(body):
    digest, _, archive = body.partition(b"\n")
    if hashlib.sha256(archive).hexdigest().encode() != digest:
        raise ValueError("程序载荷 SHA-256 不符，请重新安装对应更新包")
    return zipfile.ZipFile(io.BytesIO(archive))


def program_info(spec):
    return dict(revision=f"{spec['program_revision']:03d}", release=spec["release"],
                ledger_format=spec["ledger_format"])


def launch(root, body):
    with open_bundle(body) as archive:
        spec = json.loads(archive.read("runtime.json"))
        if "--version" in sys.argv[1:]:
            parser = argparse.ArgumentParser(allow_abbrev=False)
            parser.add_argument("--version", action="store_true")
            parser.add_argument("--run-dir", type=Path)
            parser.parse_args()
            print(json.dumps(dict(**program_info(spec), root=str(root)), ensure_ascii=False))
            return
        # All subsequent rank commands refer to this private directory for the life
        # of this controller. Replacing the shared bundle cannot affect a late rank.
        with tempfile.TemporaryDirectory(prefix="tide-c945-") as work:
            snapshot = Path(work)
            archive.extractall(snapshot)
            (snapshot / "field-root.json").write_text(json.dumps(dict(root=str(root), base=str(root / RELEASE))))
            runpy.run_path(str(snapshot / "job.py"), run_name="__main__")


def main():
    sys.dont_write_bytecode = True
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--run-dir", type=Path)
    args, _ = parser.parse_known_args()
    root = here if (here / PROGRAM).is_dir() else FIELD_ROOT
    if args.run_dir:
        root = args.run_dir.resolve().parent.parent
    if not (root / PROGRAM).is_dir() or not (root / "job.py").is_file():
        raise ValueError(f"{root} 尚未安装累计更新，请在挂卷机运行安装包 --root {root}")
    if here != root:
        entry = root / "job.py"
        os.execv(sys.executable, [sys.executable, "-B", "-u", str(entry), *sys.argv[1:]])
    store = here / PROGRAM
    # POSIX shared locks allow any number of sessions and compatible hot updates.
    # Only a ledger-format migration takes this lock exclusively before changing data.
    with (store / "ledger.lock").open("rb") as guard:
        fcntl.lockf(guard, fcntl.LOCK_SH)
        pending = store / "migration.json"
        if pending.exists():
            step = json.loads(pending.read_bytes())
            raise ValueError(f"账本升级尚未完成，请重新运行 {step['installer']} --root {here}")
        launch(here, (store / "current.bundle").read_bytes())


if __name__ == "__main__":
    try:
        main()
    except (OSError, EOFError, ValueError, RuntimeError, KeyError, zipfile.BadZipFile) as exc:
        access = f" (uid={os.geteuid()} gid={os.getegid()})" if getattr(exc, "errno", None) == errno.EACCES else ""
        sys.exit(f"R3 {type(exc).__name__} · {exc}{access}")
