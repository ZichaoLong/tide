"""Stable EFS / ModelArts job.py. A controller and its ranks use one private program snapshot."""
import argparse
import errno
import hashlib
import io
import json
import os
from pathlib import Path
import runpy
import sys
import tarfile
import tempfile
import zipfile


def atomic_file(path, body, *, create=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file() and path.read_bytes() == body:
        return
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as out:
        tmp = Path(out.name)
        try:
            out.write(body)
            out.flush()
            os.fchmod(out.fileno(), 0o644)
            os.fsync(out.fileno())
            if create:
                try:
                    os.link(tmp, path)
                except FileExistsError:
                    if path.read_bytes() != body:
                        raise ValueError(f"已有不同批次的运行清单 {path}")
            else:
                os.replace(tmp, path)
            parent = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(parent)
            finally:
                os.close(parent)
        finally:
            tmp.unlink(missing_ok=True)


def field_base(root, expected):
    for path in (root / "base", root / "r3-job-06/base"):
        catalog = path / "release.json"
        if catalog.is_file():
            body = catalog.read_bytes()
            if hashlib.sha256(body).hexdigest() != expected:
                raise ValueError(f"程序要求的冻结底包与 {catalog} 不符")
            return path, json.loads(body)
    raise ValueError(f"在 {root} 找不到冻结底包，请先解压底包或使用已有的 06 根目录")


def checked_bundle(body):
    header, separator, data = body.partition(b"\n")
    if not separator or hashlib.sha256(data).hexdigest().encode() != header:
        raise ValueError("程序包 SHA-256 不符，请重新解压更新包")
    return zipfile.ZipFile(io.BytesIO(data))


def unpack(bundle, directory):
    index = bundle.read("runtime.json")
    spec = json.loads(index)
    names = {"runtime.json", "job.py", *spec["files"]}
    if len(bundle.namelist()) != len(names) or set(bundle.namelist()) != names:
        raise ValueError("程序包目录和清单不同")
    for name in sorted(names):
        relative = Path(name)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"无效的程序路径 {name}")
        data = bundle.read(name)
        if name in spec["files"] and hashlib.sha256(data).hexdigest() != spec["files"][name]:
            raise ValueError(f"程序校验失败 {name}")
        path = directory / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    return spec


def main():
    sys.dont_write_bytecode = True
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--install", nargs="?", const="")
    parser.add_argument("--run-dir", type=Path)
    args, other = parser.parse_known_args()
    here = Path(__file__).resolve().parent
    if args.run_dir and (args.run_dir.resolve().parents[1] / "r3-program/runtime.bundle").is_file():
        root = args.run_dir.resolve().parents[1]
    elif here.name == "r3-program":
        root = here.parent
    elif here.name == "r3-efs-v6" and here.parent.name == "releases":
        root = here.parents[1]
    elif args.run_dir:
        root = args.run_dir.resolve().parents[1]
    else:
        parser.error("平台代码目录的 job.py 需要 --run-dir 指向 EFS 上的 runs/r3-ab-v6")
    program = root / "r3-program"
    public = root / "releases/r3-efs-v6/job.py"
    run = args.run_dir or root / "runs/r3-ab-v6"
    if here == public.parent and other[:1] in (["_rank"], ["_group"], ["_held"]):
        # Older pre-06 controllers alone used the public path in commands already in flight.
        legacy = root / "r3-job-06/base"
        if legacy.is_dir():
            sys.path.insert(0, str(legacy))
            return runpy.run_path(str(legacy / "job.py"), run_name="__main__")
    if args.install is not None and other:
        parser.error("--install 只接收程序包和可选的 --run-dir")
    if args.install:
        with tarfile.open(args.install, "r:gz") as archive:
            launcher = archive.extractfile("r3-program/job.py").read()
            body = archive.extractfile("r3-program/runtime.bundle").read()
    else:
        launcher = Path(__file__).read_bytes()
        body = (program / "runtime.bundle").read_bytes()
    with tempfile.TemporaryDirectory(prefix="tide-r3-program-") as temp, checked_bundle(body) as bundle:
        directory = Path(temp)
        spec = unpack(bundle, directory)
        if args.install is not None:
            base, catalog = field_base(root, spec["release"])
            manifest = run / "manifest.json"
            expected = dict(schema=catalog["schema"].replace("efs/", "efs-run/"), release=spec["release"],
                            production=catalog["production"], deadline=None)
            if manifest.exists():
                if json.loads(manifest.read_bytes()) != expected:
                    raise ValueError(f"已有运行清单与冻结批次不同 {manifest}")
            else:
                template = (base / "run-manifest.json").read_bytes()
                if json.loads(template) != expected:
                    raise ValueError("底包的初始运行清单与冻结批次不符")
                atomic_file(manifest, template, create=True)
            if args.install:
                atomic_file(program / "job.py", launcher)
                atomic_file(program / "TARGET-GUIDE.md", bundle.read("FIELD-GUIDE.md"))
                atomic_file(program / "runtime.bundle", body)
            atomic_file(public, launcher)
            print(json.dumps(dict(installed=spec["release"], runtime=hashlib.sha256(bundle.read("runtime.json")).hexdigest(),
                                  entry=str(public), run=str(run))))
            return
        portable = any(op in other for op in ("--guide", "--check-dir", "--merge-results"))
        base = root / "base" if portable else field_base(root, spec["release"])[0]
        (directory / "field-root.json").write_text(json.dumps(dict(root=str(root), base=str(base))))
        # A live update can now replace the entire EFS program. All group/rank commands
        # of this session address job.py in this instance-local directory.
        runpy.run_path(str(directory / "job.py"), run_name="__main__")


if __name__ == "__main__":
    try:
        main()
    except (OSError, EOFError, ValueError, KeyError, zipfile.BadZipFile, tarfile.TarError) as error:
        if isinstance(error, OSError) and error.errno == errno.EACCES:
            sys.exit(f"R3 PermissionError · {error} (uid={os.geteuid()} gid={os.getegid()})")
        sys.exit(f"R3 {type(error).__name__} · {error}")
