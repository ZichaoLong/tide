#!/usr/bin/env python3
"""在 Linux 挂载机测量协调器常用的小文件操作。只需 Python 3 标准库。"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import errno
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile
import time
import uuid


DEFAULT_THREADS = (1, 4, 8, 16)
RECORD_BYTES = 4096
WRITE_SAMPLES = 20
FIXTURE_FORMAT = "tide.efs.samples.v1"
NFS_OPS = {"GETATTR", "LOOKUP", "READ", "WRITE", "COMMIT", "READDIR", "READDIRPLUS",
           "OPEN", "CLOSE", "CREATE", "LINK", "RENAME", "REMOVE"}


def encode(value):
    return json.dumps(value, separators=(",", ":")).encode("ascii")


def threads_arg(value):
    try:
        counts = tuple(int(item) for item in value.split(","))
    except ValueError:
        counts = ()
    if not counts or min(counts) < 1 or len(set(counts)) != len(counts):
        raise argparse.ArgumentTypeError("并发度应为逗号分隔的不重复正整数")
    return counts


def record(number):
    row = dict(id=number, seq=1, free=list(range((1, 2, 4, 8)[number % 4])), inventory="")
    padding = RECORD_BYTES - len(encode(row))
    row["inventory"] = hashlib.shake_256(str(number).encode()).hexdigest((padding + 1) // 2)[:padding]
    return encode(row)


def write_sample(path, data):
    with path.open("xb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
        if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
            try:
                os.posix_fadvise(stream.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
                return 1
            except OSError as error:
                if error.errno not in (errno.EINVAL, errno.ENOSYS, errno.EOPNOTSUPP, errno.EPERM, errno.EACCES):
                    raise
    return 0


def prepare(folder, jobs, counts):
    records = [record(i) for i in range(jobs)]
    groups = [folder / ("read-" + str(c)) for c in counts]
    for group in groups:
        group.mkdir()

    def populate(number):
        return sum(write_sample(g / (str(number) + ".json"), records[number]) for g in groups)

    # Interleave the cohorts so their attribute caches have comparable ages.
    print("准备 {} 组 × {} 份独立的 4 KiB 状态文件".format(len(groups), jobs), flush=True)
    advised = 0
    with ThreadPoolExecutor(max_workers=min(jobs, 8, max(counts))) as pool:
        for done, n in enumerate(pool.map(populate, range(jobs)), 1):
            advised += n
            if done % max(1, math.ceil(jobs / 4)) == 0:
                print("准备 {}/{}".format(done, jobs), flush=True)
    advised += write_sample(folder / "packed.json", b"[" + b",".join(records) + b"]")
    meta = dict(format=FIXTURE_FORMAT, jobs=jobs, threads=counts, bytes_per_file=RECORD_BYTES,
                files_advised=advised)
    # Publish the manifest only after every sample has been closed.
    marker = folder / "samples.tmp"
    write_sample(marker, encode(meta))
    marker.rename(folder / "samples.json")
    return meta


def publish(path, data, exclusive):
    """Same-directory temp, file fsync, rename or exclusive link, directory fsync."""
    fd, name = tempfile.mkstemp(dir=str(path.parent))
    stage = "write/fsync"
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        if exclusive:
            stage = "link"
            os.link(name, path)
        else:
            stage = "replace"
            os.replace(name, path)
        stage = "directory fsync"
        directory = os.open(str(path.parent), os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    except OSError as error:
        raise OSError(error.errno, "{}: {}".format(stage, error.strerror), str(path)) from error
    finally:
        try:
            os.unlink(name)
        except FileNotFoundError:
            pass


def mount_sample(path):
    """Use only the closest mounted filesystem. Counters include other mount users."""
    try:
        lines = Path("/proc/self/mountstats").read_text(errors="replace").splitlines()
    except OSError:
        return "unknown", {}
    longest, kind, stats, reading = -1, "unknown", {}, False
    for line in lines:
        if line.startswith("device "):
            reading = False
            match = re.match(r"^device .*? mounted on (.*?) with fstype (\S+)", line)
            if not match:
                continue
            mount = re.sub(r"\\([0-7]{3})", lambda m: chr(int(m[1], 8)), match[1])
            if len(mount) >= longest and (str(path) == mount or str(path).startswith(mount.rstrip("/") + "/")):
                longest, kind, stats = len(mount), match[2], {}
                reading = kind in ("nfs", "nfs4")
        elif reading:
            op, _, values = line.strip().partition(":")
            fields = values.split()
            if op in NFS_OPS and fields and fields[0].isdigit():
                stats[op] = int(fields[0])
    return kind, stats


def percentiles(seconds):
    ordered = sorted(seconds)
    return {key: round(1000 * ordered[math.ceil(q * len(ordered)) - 1], 3)
            for key, q in (("p50_ms", .50), ("p95_ms", .95), ("max_ms", 1))}


def poll(pool, group, jobs):
    def read_one(name):
        path = group / name
        start = time.perf_counter()
        data = path.read_bytes()
        try:
            row = json.loads(data)
        except ValueError as error:
            raise ValueError("状态文件 JSON 损坏 " + str(path)) from error
        if (len(data) != RECORD_BYTES or not isinstance(row, dict)
                or row.get("id") != int(name[:-5]) or row.get("seq") != 1):
            raise ValueError("状态文件不完整或身份不符 " + str(path))
        return time.perf_counter() - start

    before = mount_sample(group)[1]
    start = time.perf_counter()
    names = os.listdir(group)
    listed = time.perf_counter()
    if len(names) != jobs or set(names) != {str(i) + ".json" for i in range(jobs)}:
        raise ValueError("状态文件清单不完整 " + str(group))
    times = list(pool.map(read_one, names))
    elapsed = time.perf_counter() - start
    after = mount_sample(group)[1]
    delta = {op: after[op] - n for op, n in before.items() if op in after and after[op] >= n}
    return dict(scan_s=round(elapsed, 6), list_ms=round((listed - start) * 1000, 3),
                files_per_s=round(jobs / elapsed, 1), file_read=percentiles(times), nfs_mount_ops=delta)


def read_packed(folder, jobs):
    start = time.perf_counter()
    path = folder / "packed.json"
    data = path.read_bytes()
    try:
        rows = json.loads(data)
    except ValueError as error:
        raise ValueError("合并文件 JSON 损坏 " + str(path)) from error
    if (len(data) != jobs * (RECORD_BYTES + 1) + 1 or not isinstance(rows, list) or len(rows) != jobs
            or any(not isinstance(row, dict) or row.get("id") != i or row.get("seq") != 1
                   for i, row in enumerate(rows))):
        raise ValueError("合并文件中的状态不完整 " + str(path))
    return round(1000 * (time.perf_counter() - start), 3)


def measure_writes(scratch, exclusive):
    times = []
    path = scratch / "grant.json"
    if not exclusive:
        publish(path, record(0), exclusive=False)
    for i in range(WRITE_SAMPLES):
        if exclusive:
            path = scratch / ("event-{}.json".format(i))
        data = record(i)
        start = time.perf_counter()
        publish(path, data, exclusive)
        times.append(time.perf_counter() - start)
        if path.read_bytes() != data:
            raise ValueError("发布后回读内容不同 " + str(path))
    return dict(percentiles(times), total_s=round(sum(times), 6))


def measure(samples, scratch, meta, source):
    jobs = meta["jobs"]
    report = dict(format="tide.efs.bench.v1", source=source, fixture=meta,
                  started_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                  filesystem=mount_sample(samples)[0], polls=[], write_samples=WRITE_SAMPLES)
    for count in meta["threads"]:
        group = samples / ("read-" + str(count))
        print("读并发 {}，每轮 {} 份，共两轮".format(count, jobs), flush=True)
        with ThreadPoolExecutor(max_workers=count) as pool:
            first = poll(pool, group, jobs)
            repeat = poll(pool, group, jobs)
        report["polls"].append(dict(threads=count, first=first, repeat=repeat))
        print("读并发 {}，{} 份首轮 {:.3f}s，复读 {:.3f}s，首轮单文件 P95 {:.2f}ms"
              .format(count, jobs, first["scan_s"], repeat["scan_s"], first["file_read"]["p95_ms"]), flush=True)
    report["packed_first_ms"] = read_packed(samples, jobs)
    report["packed_repeat_ms"] = read_packed(samples, jobs)
    print("测量单写者发布，覆盖与独占新建各 {} 次".format(WRITE_SAMPLES), flush=True)
    for key, exclusive in (("replace", False), ("link", True)):
        report[key] = measure_writes(scratch, exclusive)
    return report


def summary(report):
    rows = report["polls"]
    print("EFS-READ n={} c={} first_s={} repeat_s={} mount_READ={}".format(
        report["fixture"]["jobs"], ",".join(str(r["threads"]) for r in rows),
        ",".join("{:.3f}".format(r["first"]["scan_s"]) for r in rows),
        ",".join("{:.3f}".format(r["repeat"]["scan_s"]) for r in rows),
        ",".join(str(r["first"]["nfs_mount_ops"].get("READ", "-")) for r in rows)))
    print(("EFS-OP fs={} source={} file_p95_ms={} packed_ms={} replace_p95_ms={} link_p95_ms={}"
           " pub{}_s={:.3f}/{:.3f}").format(
        report["filesystem"], report["source"],
        ",".join(str(r["first"]["file_read"]["p95_ms"]) for r in rows), report["packed_first_ms"],
        report["replace"]["p95_ms"], report["link"]["p95_ms"], report["write_samples"],
        report["replace"]["total_s"], report["link"]["total_s"]))


def fixture_metadata(samples):
    marker = samples / "samples.json"
    try:
        meta = json.loads(marker.read_bytes())
    except ValueError as error:
        raise ValueError("样本清单 JSON 损坏 " + str(marker)) from error
    if not isinstance(meta, dict) or meta.get("format") != FIXTURE_FORMAT or meta.get("bytes_per_file") != RECORD_BYTES:
        raise ValueError("无法识别的测量样本 " + str(marker))
    counts = meta.get("threads")
    if (type(meta.get("jobs")) is not int or meta["jobs"] < 1 or not isinstance(counts, list) or not counts
            or not all(type(c) is int and c > 0 for c in counts) or len(set(counts)) != len(counts)):
        raise ValueError("样本清单中的作业数或并发度无效 " + str(marker))
    return meta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="EFS 上已有的可写目录。--prepared 时给样本目录")
    parser.add_argument("--jobs", type=int, help="状态文件数，默认 200")
    parser.add_argument("--threads", type=threads_arg, help="读取并发度，默认 1,4,8,16")
    parser.add_argument("--json", type=Path, metavar="FILE", help="另存详细结果")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--prepare-only", action="store_true", help="在另一个挂载客户端生成样本并保留")
    modes.add_argument("--prepared", action="store_true", help="只读已生成的样本，在其旁边另建临时目录测写")
    args = parser.parse_args()
    if args.jobs is not None and args.jobs < 1:
        parser.error("--jobs 应为正整数")
    if args.prepared and (args.jobs is not None or args.threads is not None):
        parser.error("--prepared 沿用样本的作业数和并发度")
    if args.prepare_only and args.json:
        parser.error("--json 用于测量结果")
    directory = args.directory.resolve(strict=True)
    if not directory.is_dir():
        parser.error("请给已有目录")
    jobs = args.jobs or 200
    counts = args.threads or DEFAULT_THREADS
    if args.prepare_only:
        samples = directory / ("tide-efs-samples-" + uuid.uuid4().hex[:12])
        samples.mkdir()
        print("准备可从另一挂载机读取的样本 " + str(samples), flush=True)
        try:
            prepare(samples, jobs, counts)
        except BaseException:
            shutil.rmtree(samples)
            raise
        print("样本已就绪。慢机使用 --prepared 加它所见的此目录。测毕由创建者清理 " + str(samples))
        return
    parent = directory.parent if args.prepared else directory
    with tempfile.TemporaryDirectory(prefix="tide-efs-bench-", dir=str(parent)) as tmp:
        scratch = Path(tmp)
        print("本次临时目录 " + str(scratch), flush=True)
        if args.prepared:
            samples = directory
            meta = fixture_metadata(samples)
            if samples.stat().st_dev != scratch.stat().st_dev:
                raise ValueError("样本与旁边的临时写入目录必须在同一文件系统")
        else:
            samples = scratch
            meta = prepare(samples, jobs, counts)
        report = measure(samples, scratch, meta, "prepared" if args.prepared else "self")
        print("测量完毕，正在清理本次临时目录", flush=True)
    summary(report)
    if args.json:
        data = (json.dumps(report, indent=2, allow_nan=False) + "\n").encode("utf-8")
        publish(args.json, data, exclusive=False)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError) as error:
        sys.exit("EFS-ERROR " + str(error))
    except KeyboardInterrupt:
        sys.exit(130)
