"""Install a verified base or cumulative program atomically on the field mount."""

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import stat
import subprocess
import sys
import tempfile
import time
import zipfile


def sync(path):
    fd = os.open(path, os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def load(path):
    try:
        return json.loads(path.read_bytes())
    except FileNotFoundError:
        return {}


def location(root, existing, field, default):
    """Relative paths follow the mount. Recognize an 001 default-state installation."""
    stored = Path(existing.get(field, default))
    if not stored.is_absolute():
        return Path(os.path.normpath(root / stored))
    if not stored.is_relative_to(root) and existing.get(field):
        old_root = load(root / "state/site.json").get("root")
        if old_root and Path(old_root) != root and stored.is_relative_to(old_root):
            return root / stored.relative_to(old_root)
    return stored


def public_directory(directory):
    mode = directory.stat().st_mode
    return not mode & stat.S_ISVTX and mode & 0o007 == 0o007


def group_bits(directory):
    mode = directory.stat().st_mode
    if os.environ.get("RUNQ_SHARED_PUBLIC") == "1" and not mode & stat.S_ISVTX and mode & 0o007 == 0o007:
        return 0o066
    return mode & 0o060 if mode & stat.S_ISGID and mode & 0o050 == 0o050 else 0


def install_directory(path):
    if path.is_dir():
        return
    install_directory(path.parent)
    bits = group_bits(path.parent)
    try:
        path.mkdir(mode=0o700)
    except FileExistsError:
        if not path.is_dir():
            raise
    else:
        if bits:
            path.chmod(0o777 if bits == 0o066 else 0o2710 | bits)


def install_lock(root):
    lock = root / ".site-install.lock"
    locations = load(root / "locations.json")
    state = location(root, locations, "state", "state")
    if (state / "authority/host.json").exists():
        # A standalone cumulative installer uses the same host binding as job.py apply.
        runtime = str((root / "current/runq").resolve())
        sys.path.insert(0, runtime)
        try:
            from runqlib.work_authority import authority_files
            lock = authority_files(state).with_suffix(".install")
        finally:
            sys.path.remove(runtime)
    try:
        f = lock.open("x")
    except FileExistsError:
        f = lock.open("a")
    else:
        os.fchmod(f.fileno(), 0o600 | group_bits(lock.parent))
    return f


def startup_failure(root, record, state=None):
    """Also works before the project, runq, or the selected state directory can load."""
    if state is None:
        try:
            state = location(root, load(root / "locations.json"), "state", "state")
        except (OSError, ValueError):
            pass
    candidates = [root / "startup-error.json"]
    if state:
        candidates.insert(0, state / "startup/latest-error.json")
    for path in candidates:
        try:
            if not path.parent.is_dir():
                continue
            with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as f:
                tmp = Path(f.name)
                try:
                    os.fchmod(f.fileno(), 0o600 | group_bits(path.parent))
                    json.dump(record, f, ensure_ascii=False)
                    f.flush()
                    os.fsync(f.fileno())
                    os.replace(tmp, path)
                finally:
                    tmp.unlink(missing_ok=True)
            sync(path.parent)
            return
        except OSError:
            continue


def check_activation(root, m):
    current = load(root / "current/site-release.json")
    if current and current["implementation"] != m["implementation"]:
        raise ValueError(f"实现身份冲突 current={current['implementation']} incoming={m['implementation']}；"
                         "兼容维护请从原累计包打包，新的科研批次使用独立目录")
    if (current and m["revision"] > current["revision"] and "app/r4_decisions.py" in current["files"]
            and "app/r4_decisions.py" not in m["files"]):
        raise ValueError("维护程序缺少本批已有的科研裁决及封存入口")
    locations = load(root / "locations.json")
    if locations:
        record = load(location(root, locations, "state", "state") / "site.json")
        if record and (record["base"], record["implementation"]) != (m["base"], m["implementation"]):
            raise ValueError(f"运行账本身份冲突 state={record['base']}/{record['implementation']} "
                             f"incoming={m['base']}/{m['implementation']}")
        if record and (record["site"], record["batch"], record["owners"]) != (
            locations["site"], load(root / "base/identity.json")["batch"], load(root / "base/owners.json")
        ):
            raise ValueError("运行账本与固定站名、批次或归属不同")


def update_receipt(root, incoming, current, action, revision):
    directory = root / "release-receipts"
    install_directory(directory)
    dest = directory / (incoming + "." + current + ".json")
    if not dest.exists():
        with tempfile.NamedTemporaryFile("w", dir=directory, delete=False) as handle:
            path = Path(handle.name)
            try:
                os.fchmod(handle.fileno(), 0o600 | group_bits(directory))
                json.dump(dict(incoming=incoming, active=current, action=action, revision=revision, at=time.time()), handle)
                handle.flush()
                os.fsync(handle.fileno())
                os.replace(path, dest)
                sync(directory)
            finally:
                path.unlink(missing_ok=True)
    return str(dest.relative_to(root))


def install(archive, root):
    root = root.resolve()
    install_directory(root)
    if public_directory(root):
        os.environ["RUNQ_SHARED_PUBLIC"] = "1"
    with zipfile.ZipFile(archive) as z, install_lock(root) as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        manifest = z.read("site-release.json")
        m = json.loads(manifest)
        ident = hashlib.sha256(manifest).hexdigest()
        kind = m["kind"]
        if m["schema"] != "tide.site.package.v1" or kind not in ("base", "program"):
            raise ValueError("invalid site package")
        is_base = kind == "base"
        action = "installed"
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
            check_activation(root, m)
            active = root / "current/site-release.json"
            if active.exists():
                old = active.read_bytes()
                prior = json.loads(old)["revision"]
                if prior > m["revision"]:
                    active_id = hashlib.sha256(old).hexdigest()
                    receipt = update_receipt(root, ident, active_id, "stale", prior)
                    return dict(kind=kind, id=ident, revision=m["revision"], active_revision=prior,
                                action="stale", receipt=receipt, root=str(root))
                if prior == m["revision"] and old != manifest:
                    raise ValueError("已装同号修订内容冲突")
                if old == manifest:
                    action = "already_installed"
        install_directory(dest.parent)
        existing = dest.exists()
        if existing and (dest / "site-release.json").read_bytes() != manifest:
            raise ValueError("目录已属于其他发布")
        if not existing:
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
                # The staging directory is private while incomplete. Once published,
                # every authorized reader must be able to traverse the whole program.
                shared = group_bits(root)
                if shared:
                    for metadata in ("identity.json", "site-release.json"):
                        (stage / metadata).chmod(0o644 if shared == 0o066 else 0o640)
                    for directory, _, _ in os.walk(stage, topdown=False):
                        Path(directory).chmod(0o755 if shared == 0o066 else 0o2750)
                for directory, _, _ in os.walk(stage, topdown=False):
                    sync(directory)
                stage.rename(dest)
                sync(dest.parent)
        if not is_base:
            # Before publishing the pointer, use the incoming program and parser on
            # the real base and initialized workload. This operation is mount-only.
            cmd = [sys.executable, "-I", "-B", dest / "site_workload.py", root, m["implementation"]]
            if existing:
                cmd.append("--verify-existing")
            check = subprocess.run(cmd, capture_output=True, text=True)
            if check.returncode:
                reason = (check.stderr or check.stdout).strip().splitlines()
                raise ValueError("工作集无法接续 " + (reason[-1] if reason else str(check.returncode)))
            with tempfile.TemporaryDirectory(dir=root) as tmp:
                entry = Path(tmp) / "entry"
                shutil.copyfile(dest / "bootstrap.py", entry)
                with entry.open("rb") as f:
                    os.fsync(f.fileno())
                entry.chmod(0o755)
                # The stable loader always resolves precisely one published release.
                ptr = Path(tmp) / "current"
                ptr.symlink_to(dest.relative_to(root))
                os.replace(entry, root / "job.py")
                os.replace(ptr, root / "current")
                sync(root)
        value = dict(kind=kind, id=ident, revision=m.get("revision"), action=action, root=str(root))
        if not is_base:
            value["receipt"] = update_receipt(root, ident, ident, action, m["revision"])
        return value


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
        try:
            with zipfile.ZipFile(sys.argv[0]) as package:
                rev = json.loads(package.read("site-release.json")).get("revision")
            startup_failure(a.root, dict(revision=rev, session="install", at=time.time(), reason=f"INSTALL {error}"))
        except (OSError, ValueError, KeyError, zipfile.BadZipFile):
            pass
        p.exit(1, f"INSTALL {error}\n")
