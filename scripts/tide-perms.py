#!/usr/bin/env python3
"""在已初始化的 Tide 批目录修复跨 UID 协作权限。默认仅列出处理范围。"""

import argparse
from collections import Counter
from contextlib import contextmanager
import errno
import json
import os
from pathlib import Path
import re
import stat
import sys
import time


def read(path):
    return json.loads(path.read_bytes())


def layout(root):
    current = (root / "current").resolve(strict=True)
    if current.parent != root / "programs" or not (root / "job.py").is_file():
        raise ValueError("--root 应是已安装本批 job.py 的目录")
    locations = read(root / "locations.json")

    def mounted(key):
        stored = Path(locations[key])
        # Older installations may still record the original client's absolute mount.
        if stored.is_absolute() and root not in stored.parents:
            hint = root / "state/site.json"
            old = read(hint).get("root") if hint.is_file() else None
            if old and Path(old) in stored.parents:
                stored = stored.relative_to(old)
        return (root / stored).resolve(strict=True)

    state, attempts = mounted("state"), mounted("attempts")
    program, site = read(current / "identity.json"), read(state / "site.json")
    if (program["base"], program["batch"], locations["site"]) != (site["base"], site["batch"], site["site"]):
        raise ValueError("登记的状态目录与已安装批次不符")
    if (state / "attempts").resolve(strict=True) != attempts:
        raise ValueError("登记的检查点目录与 state/attempts 指向不同")
    for path in (state, attempts):
        if path == root or path in root.parents or not path.is_dir():
            raise ValueError(f"可写目录必须独立于安装根及其上层目录 {path}")
        for fixed in (root / "base", root / "programs", root / "release-receipts"):
            if path == fixed or fixed in path.parents or path in fixed.parents:
                raise ValueError(f"登记的可写目录与安装内容重叠 {path}")
    if attempts == state or attempts in state.parents:
        raise ValueError("检查点目录应独立于状态目录或位于其下")
    local_state = Path(os.environ.get("XDG_STATE_HOME", Path.home() / ".local/state"))
    identity = Path(os.environ.get("RUNQ_AUTHORITY_HOME", local_state / "runq/authority")).expanduser().resolve()
    for path in (root, state, attempts):
        for private in (identity, (Path.home() / ".ssh").resolve()):
            if path == private or path in private.parents or private in path.parents:
                raise ValueError(f"本批目录与私人身份目录重叠 {path}  {private}")
    return state, attempts


def wanted(mode, writable, executable, *, public=False):
    if public:
        if stat.S_ISDIR(mode):
            bits = stat.S_IMODE(mode) | (0o777 if writable else 0o555)
            return bits & ~stat.S_ISVTX if writable else bits
        bits = 0o666 if writable else 0o444
        if executable or (not writable and mode & 0o111):
            bits |= 0o111
        return stat.S_IMODE(mode) | bits
    if stat.S_ISDIR(mode):
        bits = stat.S_IMODE(mode) | (0o2770 if writable else 0o2550)
        # Cross-UID atomic rename and unlink also need a non-sticky writable directory.
        return bits & ~stat.S_ISVTX if writable else bits
    bits = 0o660 if writable else 0o440
    if executable or (not writable and mode & 0o111):
        bits |= 0o110
    return stat.S_IMODE(mode) | bits


@contextmanager
def pinned(path, parent):
    # Keep a reference to this inode throughout chgrp/chmod, including during atomic replacements.
    fd = os.open(path if parent is None else path.name, os.O_PATH | os.O_NOFOLLOW, dir_fd=parent)
    try:
        yield fd
    finally:
        os.close(fd)


class Sweep:
    def __init__(self, gid, apply):
        self.gid, self.apply = gid, apply
        self.counts = Counter()
        self.last = time.monotonic()

    def note_error(self, err, path, live=False):
        if live and err.errno in (errno.ENOENT, errno.ESTALE):
            self.counts["vanished"] += 1
            return
        self.counts["errors"] += 1
        if self.counts["errors"] <= 8:
            print(f"无法处理 {path}  {err.strerror}", file=sys.stderr, flush=True)

    def permissions(self, path, fd, info, writable, executable):
        needed = wanted(info.st_mode, writable, executable, public=self.gid is None)
        self.counts["seen"] += 1
        if (self.gid is None or info.st_gid == self.gid) and stat.S_IMODE(info.st_mode) == needed:
            return
        self.counts["differ"] += 1
        if not self.apply:
            return
        target = f"/proc/self/fd/{fd}"
        try:
            if self.gid is not None and info.st_gid != self.gid:
                os.chown(target, -1, self.gid)
                # chgrp may clear set-ID bits. Use the resulting mode.
                info = os.fstat(fd)
                needed = wanted(info.st_mode, writable, executable, public=self.gid is None)
            if stat.S_IMODE(info.st_mode) != needed:
                os.chmod(target, needed)
            final = os.fstat(fd)
            if (self.gid is not None and final.st_gid != self.gid) or stat.S_IMODE(final.st_mode) != needed:
                raise OSError(errno.EPERM, "属组或权限未生效")
            self.counts["fixed"] += 1
        except OSError as err:
            self.note_error(err, f"{path} (uid:gid={info.st_uid}:{info.st_gid})", live=True)

    def entry(self, path, writable, *, tree=False, parent=None, device=None, omit=None, executable=False,
              optional=False):
        try:
            with pinned(path, parent) as fd:
                info = os.fstat(fd)
                directory = stat.S_ISDIR(info.st_mode)
                if ((device is not None and device != info.st_dev)
                        or not (directory or stat.S_ISREG(info.st_mode))):
                    self.counts["skipped"] += 1
                    return
                self.permissions(path, fd, info, writable, executable)
                if time.monotonic() - self.last >= 20:
                    self.report("进行中")
                    self.last = time.monotonic()
                if directory and tree:
                    with os.scandir(f"/proc/self/fd/{fd}") as children:
                        for child in children:
                            dest = path / child.name
                            if dest != omit:
                                self.entry(dest, writable, tree=True, parent=fd, device=info.st_dev, omit=omit,
                                           executable=not writable and dest.parts[-2:] == ("runq", "runq"))
        except OSError as err:
            if not (optional and err.errno == errno.ENOENT):
                self.note_error(err, path, live=parent is not None)

    def report(self, label):
        c = self.counts
        print(f"{label} 已查={c['seen']} 发现差异={c['differ']} 已修={c['fixed']} "
              f"已消失={c['vanished']} 跳过链接/其他卷/特殊文件={c['skipped']} 错误={c['errors']}", flush=True)


def run(args):
    root = args.root.resolve(strict=True)
    state, attempts = layout(root)
    policy = "共享读写（任意 UID）" if args.gid is None else f"共享组 {args.gid}"
    print(f"安装根 {root}\n状态   {state}\n检查点 {attempts}\n权限 {policy}  范围 {args.part}", flush=True)
    if not (args.check or args.apply):
        print("以上应为本批专用目录。加 --apply 执行，加 --check 只扫描并统计差异。")
        return 0
    sweep = Sweep(args.gid, args.apply)
    if args.part != "checkpoints":
        sweep.entry(root, True)
        for name in ("locations.json", ".site-run.lock", ".site-install.lock", "startup-error.json",
                     "job.py", "tide-service.py", "tide-retry.py", "tide-perms.py", "开跑.md"):
            sweep.entry(root / name, name.endswith((".json", ".lock")), executable=name in ("job.py", "tide-service.py"),
                        optional=name not in ("locations.json", "job.py"))
        programs = root / "programs"
        sweep.entry(programs, True)
        sweep.entry(attempts, True)
        sweep.entry(state, True, tree=True, omit=attempts)
        sweep.entry(root / "release-receipts", True, tree=True, optional=True)
        for release in programs.iterdir():
            if re.fullmatch(r"[a-f0-9]{64}", release.name):
                sweep.entry(release, False, tree=True)
        sweep.entry(root / "base", False, tree=True)
        sweep.report("控制与安装目录")
    if args.part != "control":
        sweep.entry(attempts, True, tree=True)
    sweep.report("本次合计")
    return int(bool(sweep.counts["errors"] or (args.check and sweep.counts["differ"])))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path, help="job.py 所在的本批专用目录")
    policy = parser.add_mutually_exclusive_group(required=True)
    policy.add_argument("--public", action="store_true", help="本批共享目录允许任意 UID 协作，无需 GID")
    policy.add_argument("--gid", type=int, help="慢机与作业实际共有的数字 GID")
    parser.add_argument("--part", choices=("all", "control", "checkpoints"), default="all",
                        help="control 先修安装、账本及检查点根，checkpoints 扫描历史尝试及分片")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--check", action="store_true", help="只查权限，有差异或错误时返回非零")
    group.add_argument("--apply", action="store_true", help="原地调整属组和必要的权限位")
    args = parser.parse_args()
    if args.gid is not None and not 0 <= args.gid < 2**32 - 1:
        parser.error("--gid 需要有效的数字组号")
    try:
        sys.exit(run(args))
    except (OSError, ValueError, KeyError) as err:
        sys.exit(f"权限工具 {err}")
