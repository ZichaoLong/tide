"""Install a self-contained c945 revision. Invoked from the verified single-file distribution."""
import argparse
import errno
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

from r3_c945_job import PROGRAM, RELEASE, RUN, launch, open_bundle, program_info
from r3_field_bootstrap import unpack


# A future write-format change supplies every idempotent step since format 1.
# Steps are keyed by destination format and may only touch their declared ledger data.
MIGRATIONS = {}


def digest(body):
    return hashlib.sha256(body).hexdigest()


def sync_dir(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def publish(store, path, body):
    """The installer lock owns this staging name, including leftovers from a killed installer."""
    stage = store / (".next-" + path.name)
    stage.unlink(missing_ok=True)
    try:
        with stage.open("xb") as out:
            out.write(body)
            out.flush()
            os.fchmod(out.fileno(), 0o644)
            os.fsync(out.fileno())
        os.replace(stage, path)
        sync_dir(path.parent)
    finally:
        stage.unlink(missing_ok=True)


def check_base(root, spec):
    base = root / RELEASE
    raw = (base / "release.json").read_bytes()
    if digest(raw) != spec["release"]:
        raise ValueError(f"{base}/release.json 与本包要求的原始 c945 批次不同")
    catalog = json.loads(raw)
    manifest = root / RUN / "manifest.json"
    expected = dict(schema=catalog["schema"].replace("efs/", "efs-run/"), production=catalog["production"],
                    release=spec["release"], deadline=None)
    if json.loads(manifest.read_bytes()) != expected:
        raise ValueError(f"运行清单与冻结发布不符 {manifest}")
    if digest((base / "job.py").read_bytes()) != catalog["files"]["job.py"]["sha256"]:
        raise ValueError(f"冻结入口已变更，请选取由原始 c945 解出的目录 {base}/job.py")


def live_sessions(root, *, incompatible_with=None):
    run = root / RUN
    owners = []
    for allocation in sorted((run / "results/sessions").glob("*/allocation.json")):
        owner = allocation.parent.name
        heartbeat = run / "state/sessions" / (owner + ".json")
        status = allocation.with_name("status.json")
        if (not heartbeat.is_file() or abs(time.time() - json.loads(heartbeat.read_bytes())["at"]) > 120
                or status.is_file() and json.loads(status.read_bytes()).get("state") == "stopped"):
            continue
        runtime = json.loads(allocation.read_bytes()).get("device_runtime") or {}
        if incompatible_with is None or runtime.get("protocol") != incompatible_with:
            owners.append(owner)
    return owners


def activate(root, store, body, spec, old_format, installer):
    pending = store / "migration.json"
    target = spec["ledger_format"]
    if not pending.exists() and old_format == target:
        publish(store, store / "current.bundle", body)
        return
    if target < old_format or any(n not in MIGRATIONS for n in range(old_format + 1, target + 1)):
        raise ValueError(f"本包缺少完整的账本迁移 {old_format} → {target}")
    with (store / "ledger.lock").open("r+b") as guard:
        try:
            fcntl.lockf(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            if exc.errno not in (errno.EAGAIN, errno.EACCES):
                raise
            owners = live_sessions(root)
            raise ValueError("写入格式升级需要自然排空会话 " + (", ".join(owners) or "（有入口正在启动或查询）")
                             + "，随后重跑同一安装命令") from exc
        # A writer started from a pre-series executable does not hold our POSIX lock.
        owners = live_sessions(root)
        if owners:
            raise ValueError("写入格式升级需要自然排空会话 " + ", ".join(owners))
        if pending.exists():
            state = json.loads(pending.read_bytes())
            if state["bundle"] != digest(body):
                raise ValueError("请先重跑中断的安装包 " + state["installer"])
        else:
            state = dict(bundle=digest(body), installer=installer, completed=old_format)
            publish(store, pending, json.dumps(state).encode())
        for n in range(state["completed"] + 1, target + 1):
            MIGRATIONS[n](root)
            state["completed"] = n
            publish(store, pending, json.dumps(state).encode())
        publish(store, store / "current.bundle", body)
        pending.unlink()
        sync_dir(store)


def install(root, body, entry, installer):
    with open_bundle(body) as archive, tempfile.TemporaryDirectory() as work:
        spec = unpack(archive, Path(work))
    if digest(entry) != spec["entry_sha256"] or spec["files"]["c945-launcher.py"] != spec["entry_sha256"]:
        raise ValueError("顶层入口与更新清单 SHA-256 不符")
    check_base(root, spec)
    store = root / PROGRAM
    store.mkdir(exist_ok=True)
    public = root / "job.py"
    with (store / "install.lock").open("a+b") as lock:
        fcntl.lockf(lock, fcntl.LOCK_EX)
        current = store / "current.bundle"
        previous = None
        if current.exists():
            with open_bundle(current.read_bytes()) as archive:
                previous = json.loads(archive.read("runtime.json"))
                previous_entry = archive.read("c945-launcher.py")
            if digest(previous_entry) != previous["entry_sha256"]:
                raise ValueError(f"已安装版本的入口摘要不符 {current}")
            if previous["release"] != spec["release"]:
                raise ValueError(f"已安装程序属于另一批次 {current}")
        old_revision = previous["program_revision"] if previous else 0
        revision = spec["program_revision"]
        report = dict(root=str(root), entry=str(public), run=str(root / RUN))
        pending_file = store / "migration.json"
        pending = pending_file.exists()
        if pending:
            interrupted = json.loads(pending_file.read_bytes())
            if interrupted["bundle"] != digest(body):
                raise ValueError("请先重跑中断的安装包 " + interrupted["installer"])
        if revision == old_revision and current.read_bytes() != body:
            raise ValueError(f"修订 {revision:03d} 已绑定其他内容，请核对发布摘要")
        entry_hash = digest(public.read_bytes()) if public.is_file() else None
        allowed_entries = {spec["entry_sha256"], previous["entry_sha256"] if previous else None}
        # If publication was interrupted between bundle and launcher, this records
        # the last installed public file, even when the next installer skips a revision.
        installed_entry = store / "entry.sha256"
        if installed_entry.is_file():
            allowed_entries.add(installed_entry.read_text().strip())
        if public.is_symlink() or public.exists() and (not public.is_file() or entry_hash not in allowed_entries):
            raise ValueError(f"顶层入口已有不同内容，已保留 {public}")
        if not previous:
            old_writers = live_sessions(root, incompatible_with=spec["protocol"])
            if old_writers:
                raise ValueError("原协议会话仍在写入，请自然排空后重试 " + ", ".join(old_writers))
        guard = store / "ledger.lock"
        if not guard.exists():
            publish(store, guard, b"")
        if revision > old_revision or pending:
            activate(root, store, body, spec, previous["ledger_format"] if previous else 1, installer)
        if revision < old_revision:
            spec, entry = previous, previous_entry
        # The public v1 launcher can dispatch every v1 envelope. Publish it only
        # after activation succeeds; an incompatible live ledger keeps both old files.
        if entry_hash != spec["entry_sha256"]:
            publish(store, public, entry)
        if not installed_entry.exists() or installed_entry.read_text().strip() != spec["entry_sha256"]:
            publish(store, installed_entry, spec["entry_sha256"].encode())
        sync_dir(root)
        if revision < old_revision:
            return dict(report, status="newer_installed", requested=f"{revision:03d}", **program_info(spec))
        return dict(report, status="already_installed" if revision == old_revision and not pending else "installed",
                    **program_info(spec))


def main(distribution, installer):
    parser = argparse.ArgumentParser(description="在原始 c945 或任一先前累计版本上安装。也可携包验收两站结果。",
                                     allow_abbrev=False)
    parser.add_argument("--root", type=Path, help="含 objects、releases、runs 的 EFS 根目录")
    args, other = parser.parse_known_args()
    body = (distribution / "runtime.bundle").read_bytes()
    if args.root is not None:
        if other:
            parser.error("--root 安装只接收一个 EFS 根目录")
        report = install(args.root.resolve(strict=True), body, (distribution / "r3_c945_job.py").read_bytes(), installer)
        with open_bundle(body) as bundle:
            k1 = json.loads(bundle.read('runtime.json')).get('k1_trial')
        if k1 and report['status'] != 'newer_installed':
            root = args.root.resolve(strict=True)
            role = root / RUN / 'state/role.json'
            if not role.is_file() or json.loads(role.read_bytes())['role'] == 'target-npu':
                result = subprocess.run([sys.executable, '-B', str(root/'job.py'), '--enroll-k1'],
                                        stdout=subprocess.PIPE, text=True)
                if result.returncode:
                    raise ValueError('程序已安装，K1 登记未完成。排除上方错误后重跑同一安装命令。')
                report['k1_enrollment'] = json.loads(result.stdout)
        print(json.dumps(report, ensure_ascii=False))
    elif ("--merge-results" in other or "--results" in other and "--check-dir" in other
          or other == ["--guide"]):
        launch(distribution, body)
    else:
        parser.error("安装请指定 --root。便携命令有 --guide、--merge-results 和 --results --check-dir")
