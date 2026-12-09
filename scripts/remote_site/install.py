"""Install a verified base or cumulative program atomically on the field mount."""

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import sys
import tempfile
import zipfile


def sync(path):
    fd = os.open(path, os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def install(archive, root):
    root = root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as z, (root / ".site-install.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        manifest = z.read("site-release.json")
        m = json.loads(manifest)
        ident = hashlib.sha256(manifest).hexdigest()
        kind = m["kind"]
        if m["schema"] != "tide.site.package.v1" or kind not in ("base", "program"):
            raise ValueError("invalid site package")
        is_base = kind == "base"
        expected = {"site-release.json", *("payload/" + k for k in m["files"])}
        if not is_base:
            expected.add("__main__.py")
        if set(z.namelist()) != expected or len(z.namelist()) != len(expected):
            raise ValueError("unexpected archive members")
        dest = root / ("base" if is_base else "programs/" + ident)
        if not is_base:
            base = (root / "base/site-release.json").read_bytes()
            if hashlib.sha256(base).hexdigest() != m["base"]:
                raise ValueError("该程序属于另一基线")
            active = root / "current/site-release.json"
            if active.exists():
                old = active.read_bytes()
                if json.loads(old)["revision"] >= m["revision"] and old != manifest:
                    raise ValueError("已装修订较新或同号内容冲突")
        dest.parent.mkdir(exist_ok=True)
        if dest.exists() and (dest / "site-release.json").read_bytes() != manifest:
            raise ValueError("目录已属于其他发布")
        if not dest.exists():
            with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
                stage = Path(tmp) / "tree"
                stage.mkdir()
                for name, rec in m["files"].items():
                    rel = PurePosixPath(name)
                    if (
                        rel.is_absolute()
                        or ".." in rel.parts
                        or str(rel) != name
                        or name in ("site-release.json", "identity.json")
                    ):
                        raise ValueError("invalid payload path")
                    target = stage / name
                    target.parent.mkdir(parents=True, exist_ok=True)
                    digest = hashlib.sha256()
                    with z.open("payload/" + name) as src, target.open("xb") as out:
                        for chunk in iter(lambda: src.read(1024**2), b""):
                            out.write(chunk)
                            digest.update(chunk)
                        os.fchmod(out.fileno(), rec["mode"])
                        out.flush()
                        os.fsync(out.fileno())
                    if (
                        target.stat().st_size != rec["bytes"]
                        or digest.hexdigest() != rec["sha256"]
                    ):
                        raise ValueError("content mismatch: " + name)
                with (stage / "identity.json").open("x") as f:
                    json.dump({k: v for k, v in m.items() if k != "files"}, f)
                    f.flush()
                    os.fsync(f.fileno())
                with (stage / "site-release.json").open("xb") as f:
                    f.write(manifest)
                    f.flush()
                    os.fsync(f.fileno())
                for directory, _, _ in os.walk(stage, topdown=False):
                    sync(directory)
                stage.rename(dest)
                sync(dest.parent)
        if not is_base:
            with tempfile.TemporaryDirectory(dir=root) as tmp:
                entry = Path(tmp) / "entry"
                shutil.copyfile(dest / "bootstrap.py", entry)
                with entry.open("rb") as f:
                    os.fsync(f.fileno())
                entry.chmod(0o755)
                # The stable loader always resolves precisely one published release.
                ptr = Path(tmp) / "current"
                ptr.symlink_to(dest.relative_to(root))
                os.replace(ptr, root / "current")
                os.replace(entry, root / "job.py")
                sync(root)
        return dict(kind=kind, id=ident, revision=m.get("revision"), root=str(root))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--base", type=Path, help="当前累计程序对应的首次固定输入 ZIP64 包")
    a = p.parse_args()
    try:
        if a.base:
            with (
                zipfile.ZipFile(a.base) as large,
                zipfile.ZipFile(sys.argv[0]) as small,
            ):
                base = large.read("site-release.json")
                update = json.loads(small.read("site-release.json"))
                if (
                    json.loads(base).get("kind") != "base"
                    or update.get("base") != hashlib.sha256(base).hexdigest()
                ):
                    raise ValueError("大输入包与所选累计程序不匹配")
            install(a.base, a.root)
        print(json.dumps(install(sys.argv[0], a.root), ensure_ascii=False))
    except (OSError, ValueError, KeyError, zipfile.BadZipFile) as error:
        p.exit(1, f"INSTALL {error}\n")
