"""Publish the frozen R3 field base independently of the replaceable controller."""
import gzip
import hashlib
import io
from pathlib import Path
import tarfile
import tempfile
import os
import zipfile

from r3_efs.assets import sha
from r3_efs.sites import BASE


HERE = Path(__file__).resolve().parent


def base_package(root, destination):
    from r3_window_target import RELEASE, RUN, archive_members, package

    if sha(root / RELEASE / "release.json") != BASE:
        raise ValueError("底包与 c945 冻结批次不符")
    members = []
    for head, source, digest in archive_members(root):
        path = Path(head.name)
        if path.is_relative_to(RELEASE):
            head.name = (Path("base") / path.relative_to(RELEASE)).as_posix()
        elif path == RUN / "manifest.json":
            head.name = "base/run-manifest.json"
        elif path.parts[0] != "objects" and head.name != "TARGET-INPUTS.sha256":
            continue
        head.mode |= 0o444
        members.append((head, source, digest))
    return package(root, destination, members=sorted(members, key=lambda member: member[0].name))


def runtime_bundle(bundle):
    """Freeze the private rank entry and the complete program in one checksummed blob."""
    entry = (HERE / "r3_window_plain_job.py").read_bytes()
    buf = io.BytesIO(bundle.read_bytes())
    with zipfile.ZipFile(buf, "a") as archive:
        index = archive.read("runtime.json")
        guide = archive.read("FIELD-GUIDE.md")
        entry = entry.replace(b"@RUNTIME_INDEX_SHA256@", hashlib.sha256(index).hexdigest().encode())
        archive.writestr(zipfile.ZipInfo("job.py"), entry, compress_type=zipfile.ZIP_DEFLATED)
    body = buf.getvalue()
    return hashlib.sha256(body).hexdigest().encode() + b"\n" + body, guide


def program_package(bundle, destination):
    body, guide = runtime_bundle(bundle)
    files = {"job.py": (HERE / "r3_field_bootstrap.py").read_bytes(), "TARGET-GUIDE.md": guide,
             "runtime.bundle": body}
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as temp:
        path = Path(temp) / destination.name
        with path.open("wb") as stream, gzip.GzipFile(filename="", fileobj=stream, mode="wb", mtime=0) as compressed, \
                tarfile.open(fileobj=compressed, mode="w|") as archive:
            for name, data in files.items():
                member = tarfile.TarInfo("r3-program/" + name)
                member.size, member.mode = len(data), 0o644
                archive.addfile(member, io.BytesIO(data))
        digest = sha(path)
        side = path.with_suffix(path.suffix + ".sha256")
        side.write_text(f"{digest}  {destination.name}\n")
        for src in (path, side):
            dest = destination.parent / src.name
            try:
                os.link(src, dest)
            except FileExistsError:
                if sha(src) != sha(dest):
                    raise ValueError("已有不同内容的发布文件 " + str(dest))
    return dict(file=str(destination), bytes=destination.stat().st_size, sha256=digest)
