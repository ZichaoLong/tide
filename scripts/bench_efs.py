#!/usr/bin/env python3
"""在 Linux 挂载机测量协调器常用的小文件操作。只需 Python 3 标准库。"""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
import errno
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import shlex
import shutil
import stat
import sys
import tempfile
import threading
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


def publish(path, data, exclusive, mode=None):
    """Same-directory temp, file fsync, rename or exclusive link, directory fsync."""
    fd, name = tempfile.mkstemp(dir=str(path.parent))
    stage = "write/fsync"
    try:
        with os.fdopen(fd, "wb") as stream:
            if mode is not None:
                os.fchmod(stream.fileno(), mode)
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


FIELD_FORMAT = "tide.efs.field.v1"
TRACE_FORMAT = "tide.efs.events.v1"
FIELD_SEED = 260213
FIELD_SIZES = (32, 64, 200)


def field_trace(case, jobs, window, seed=FIELD_SEED):
    """Finite, open-loop lifecycle inputs. Times are seconds relative to the producer start."""
    rng = random.Random(seed)
    window = float(window)
    duration = window
    initial = min(32, jobs) if case == "ramp" else jobs
    active, history = {}, []
    generations = {}

    def join(slot, at):
        gen = generations.get(slot, 0) + 1
        generations[slot] = gen
        row = dict(slot=slot, gen=gen, sid="s{:04d}g{:03d}".format(slot, gen),
                   birth=at, offer=at, end=None, death=None)
        history.append(row)
        active[slot] = row
        return row

    def leave(slot, at, death):
        row = active.pop(slot)
        row.update(end=at, death=death)
        if row["offer"] is not None and row["offer"] >= at:
            row["offer"] = None

    def turnover(slot, at, back, death):
        leave(slot, at, death)
        join(slot, back)

    for slot in range(initial):
        join(slot, 0.)
    slots = list(active)
    rng.shuffle(slots)
    if case in ("baseline", "burst", "wide", "singles"):
        duration = 0.
    elif case in ("heartbeat", "sparse", "spread"):
        if case != "spread":
            duration = window / 5
        for i, slot in enumerate(slots):
            eligible = case == "spread" or (case == "sparse" and i < max(1, jobs // 10))
            n = max(1, jobs // 10) if case == "sparse" else jobs
            active[slot]["offer"] = duration * (i + 1) / (n + 1) if eligible else None
    elif case.startswith("turnover-"):
        rate = int(case.split("-")[1])
        duration = 2 * window
        # Long-lived members also become eligible during churn.
        for slot in slots:
            active[slot]["offer"] = rng.uniform(window / 4, window)
        for minute in range(2):
            for i, slot in enumerate(rng.sample(slots, min(rate, jobs))):
                at = window * (minute + (i + 1) / (rate + 1))
                turnover(slot, at, at, "hard" if i % 2 == 0 else "stop")
    elif case == "drop":
        for slot in slots:
            active[slot]["offer"] = window / 4
        for i, slot in enumerate(slots[:max(1, jobs // 4)]):
            turnover(slot, window / 2, window * (1.5 + .25 * i / max(1, jobs // 4)), "hard")
        duration = 1.75 * window
    elif case == "ramp":
        for at, target in ((.20, min(64, jobs)), (.40, jobs), (.60, initial), (.85, min(64, jobs))):
            for slot in range(len(active), target):
                join(slot, at * window)
            for slot in sorted(set(active) - set(range(target))):
                leave(slot, at * window, "hard" if slot % 2 else "stop")
        for i in range(initial):
            active[i]["offer"] = window * .55
    elif case == "fault":
        if jobs < 5:
            raise ValueError("抢占场景至少需要五个会话")
        duration = .6 * window
        for slot, phase in enumerate(("before_grant", "after_ready", "after_start")):
            first = active[slot]
            first["cut"] = phase
            if phase == "before_grant":
                first["offer"] = None
            next_row = join(slot, 0.)
            next_row.update(after_cut=first["sid"], gap=.06 * window)
        active[3]["pause"] = [.12 * window, .45 * window]
        active[3]["offer"] = .50 * window
        turnover(4, .18 * window, .4 * window, "stop")
    else:
        raise ValueError("未知现场场景 " + case)
    for row in history:
        row["tasks"] = 8 if case == "singles" else 1
        row["ranks"] = 8 if case == "wide" else 1
        if case in ("spread", "sparse", "burst", "fault"):
            row["ranks"] = (1, 2, 4, 8)[row["slot"] % 4]
    return dict(format=TRACE_FORMAT, case=case, jobs=jobs, window_s=window, seed=seed,
                duration_s=duration, heartbeat_s=min(2., max(.05, window / 30)),
                sessions=history)


class FieldVolume:
    """Disjoint on-volume mailboxes for this trial. Only its coordinator publishes decisions."""

    boxes = ("reports", "claims", "grants", "ready", "starts", "receipts")

    def __init__(self, path, create=False):
        self.path = path
        self.counters = {}
        self.lock = threading.Lock()
        permissions = path.stat().st_mode
        self.mode = (0o600 | (permissions & 0o060)) if permissions & stat.S_ISGID else None
        if create:
            for name in self.boxes:
                box = path / name
                box.mkdir()
                if self.mode is not None:
                    box.chmod(0o2700 | (permissions & 0o070))

    def counted(self, key, start, missing=False):
        elapsed = time.monotonic() - start
        with self.lock:
            row = self.counters.setdefault(key, dict(count=0, missing=0, total_s=0., max_s=0.))
            row["count"] += 1
            row["missing"] += int(missing)
            row["total_s"] += elapsed
            row["max_s"] = max(elapsed, row["max_s"])

    def put(self, box, name, value, exclusive=False):
        start = time.monotonic()
        publish(self.path / box / (name + ".json"), encode(value), exclusive, self.mode)
        self.counted("put/" + box, start)

    def get(self, box, name):
        path = self.path / box / (name + ".json")
        start = time.monotonic()
        try:
            data = path.read_bytes()
        except FileNotFoundError:
            self.counted("get/" + box, start, True)
            return None
        self.counted("get/" + box, start)
        try:
            return json.loads(data)
        except ValueError as error:
            raise ValueError("现场消息 JSON 损坏 " + str(path)) from error

    def names(self, box):
        start = time.monotonic()
        names = sorted(name[:-5] for name in os.listdir(self.path / box) if name.endswith(".json"))
        self.counted("list/" + box, start)
        return names


def task_name(sid, task):
    return "{}-t{}".format(sid, task)


class FieldPeer:
    """Bounded producers and rank stand-ins. They learn grants and starts exclusively from EFS."""

    def __init__(self, volume, trace, origin, end):
        self.volume, self.trace, self.origin, self.end = volume, trace, origin, end
        self.rows = {s["sid"]: s for s in trace["sessions"]}
        self.log = {s: dict(seq=0, ready={}, rank_writes={}, started={}) for s in self.rows}
        self.stop = threading.Event()
        self.padding = {sid: json.loads(record(s["slot"]))["inventory"] for sid, s in self.rows.items()}

    def now(self):
        return time.monotonic() - self.origin

    def birth(self, row):
        if "after_cut" in row:
            previous = self.log[row["after_cut"]].get("cut")
            return None if previous is None else previous + row["gap"]
        return row["birth"]

    def report(self, sid):
        row, log = self.rows[sid], self.log[sid]
        now = self.now()
        birth = self.birth(row)
        if birth is None or now < birth or "cut" in log or time.monotonic() >= self.end:
            return
        dead = row["end"] is not None and now >= row["end"]
        if dead and row["death"] == "hard":
            log["cut"] = now
            return
        pause = row.get("pause")
        if pause and pause[0] <= now < pause[1]:
            return
        due = None if row["offer"] is None else birth + row["offer"] - row["birth"]
        free = due is not None and now >= due
        heartbeat = self.trace["heartbeat_s"]
        if self.trace["case"].startswith("turnover") and row["slot"] % 16 == 0:
            heartbeat /= 4
        resumed = pause and now >= pause[1] and "resumed" not in log
        if (not dead and not resumed and "written" in log and free == log["free"]
                and now - log["written"] < heartbeat):
            return
        seq = log["seq"] + 1
        total_cards = 8 if self.trace["case"] in ("wide", "singles") else (1, 2, 4, 8)[row["slot"] % 4]
        report = dict(sid=sid, slot=row["slot"], gen=row["gen"], seq=seq, free=free,
                      stopped=dead, cards=list(range(total_cards)), inventory="")
        report["inventory"] = self.padding[sid][:RECORD_BYTES - len(encode(report))]
        self.volume.put("reports", sid, report)
        stamp = self.now()
        log.setdefault("joined", stamp)
        log.update(seq=seq, written=stamp, free=free)
        if free and not dead and "offered" not in log:
            log.update(offer_due=due, offer_began=now, offered=stamp)
        if resumed:
            log["resumed"] = stamp
        if dead or row.get("cut") == "before_grant":
            log["cut"] = stamp

    def acknowledge(self, sid):
        row, log = self.rows[sid], self.log[sid]

        def live():
            return (not self.stop.is_set() and "cut" not in log and time.monotonic() < self.end
                    and (row["end"] is None or self.now() < row["end"]))

        if "offered" not in log or not live():
            return
        count, world = row["tasks"], row["ranks"]
        if "grant_seen" not in log:
            grant = self.volume.get("grants", sid)
            if grant is None or not live():
                return
            if grant != dict(sid=sid, gen=row["gen"], tasks=count, ranks=world):
                raise ValueError("授权身份或组形状错误 " + sid)
            log["grant_seen"] = self.now()
            if "after_cut" in row:
                # Inject an old-generation receipt only after the new grant was actually seen.
                old = row["after_cut"]
                self.volume.put("receipts", task_name(old, 0), dict(sid=old, gen=self.rows[old]["gen"],
                                task=0, state="completed"), True)
                log["late_sent"] = self.now()
        for task in range(count):
            key = str(task)
            if not live():
                break
            if key not in log["ready"]:
                for rank in range(world):
                    if not live():
                        return
                    name = task_name(sid, task) + "-r" + str(rank)
                    self.volume.put("ready", name, dict(sid=sid, task=task, rank=rank), True)
                    log["rank_writes"][key] = rank + 1
                log["ready"][key] = self.now()
                if row.get("cut") == "after_ready":
                    log["cut"] = self.now()
                    return
            if key not in log["started"] and live():
                start = self.volume.get("starts", task_name(sid, task))
                if start is not None and live():
                    if start != dict(sid=sid, gen=row["gen"], task=task):
                        raise ValueError("开工许可身份错误 " + sid)
                    log["started"][key] = self.now()
                    if row.get("cut") == "after_start":
                        log["cut"] = self.now()
                        return

    def finished(self, at=None):
        if (self.now() if at is None else at) < self.trace["duration_s"]:
            return False
        for sid, row in self.rows.items():
            log = self.log[sid]
            if row["end"] is not None or row.get("cut"):
                if "cut" not in log:
                    return False
            elif ("joined" not in log or row.get("pause") and "resumed" not in log or
                  row["offer"] is not None and len(log["started"]) != row["tasks"]):
                return False
        return True

    def loop(self, fn):
        try:
            with ThreadPoolExecutor(max_workers=min(8, len(self.rows))) as pool:
                while not self.stop.is_set() and time.monotonic() < self.end:
                    list(pool.map(fn, self.rows))
                    if fn == self.acknowledge and self.finished():
                        self.stop.set()
                    self.stop.wait(min(.15, self.trace["heartbeat_s"] / 2))
        finally:
            self.stop.set()

    def run(self):
        with ThreadPoolExecutor(max_workers=2) as pool:
            jobs = [pool.submit(self.loop, fn) for fn in (self.report, self.acknowledge)]
            try:
                for job in as_completed(jobs):
                    job.result()
            finally:
                self.stop.set()
        elapsed = self.now()
        return dict(sessions=self.log, elapsed_s=elapsed, complete=self.finished(elapsed))


class FieldAuthority:
    """I/O benchmark with one decision writer. Real 002 policy is checked in a separate replay."""

    def __init__(self, volume, trace, origin, end):
        self.volume, self.trace, self.origin, self.end = volume, trace, origin, end
        self.rows = {s["sid"]: s for s in trace["sessions"]}
        self.log = {s: dict(reads=0, max_gap=0., claimed={}, started={}) for s in self.rows}
        self.current = {}
        self.ready = {}
        self.ready_at = {}
        self.stale = []
        self.sweeps = []

    def now(self):
        return time.monotonic() - self.origin

    def observe(self, box, key):
        if time.monotonic() >= self.end:
            return None
        value = self.volume.get(box, key)
        if value is None:
            return None
        return box, key, value, self.now()

    def decision(self, item):
        if time.monotonic() >= self.end:
            return
        box, key, msg, observed = item
        sid = msg["sid"]
        row = self.rows[sid]
        slot, gen = row["slot"], row["gen"]
        log = self.log[sid]
        if box == "reports":
            if (key, msg["slot"], msg["gen"]) != (sid, slot, gen):
                raise ValueError("会话上报身份不符 " + key)
            if gen < self.current.get(slot, 0):
                return
            self.current[slot] = gen
            if msg["stopped"]:
                log["stop_seen"] = observed
                return
            if not msg["free"] or "grant" in log:
                return
            log["decision_began"] = self.now()
            for task in range(row["tasks"]):
                if time.monotonic() >= self.end:
                    return
                self.volume.put("claims", task_name(sid, task), dict(sid=sid, gen=gen, task=task), True)
                log["claimed"][str(task)] = self.now()
            self.volume.put("grants", sid, dict(sid=sid, gen=gen, tasks=row["tasks"], ranks=row["ranks"]))
            log["grant"] = self.now()
            return
        if box == "receipts":
            if (key, msg["gen"], msg["state"]) != (task_name(sid, msg["task"]), gen, "completed"):
                raise ValueError("完成回执身份不符 " + key)
            self.stale.append(dict(sid=sid, at=observed, rejected=self.current.get(slot, 0) != gen))
            return
        task, rank = msg["task"], msg["rank"]
        if (key != task_name(sid, task) + "-r" + str(rank) or not 0 <= task < row["tasks"]
                or not 0 <= rank < row["ranks"]):
            raise ValueError("就绪回执身份不符 " + key)
        if self.current.get(slot) != gen or "stop_seen" in log:
            return
        group = self.ready.setdefault((sid, task), set())
        group.add(rank)
        self.ready_at[sid, task] = max(observed, self.ready_at.get((sid, task), 0.))
        if len(group) == row["ranks"]:
            log.setdefault("all_ready_seen", {})[str(task)] = self.ready_at[sid, task]
            self.volume.put("starts", task_name(sid, task), dict(sid=sid, gen=gen, task=task), True)
            log["started"][str(task)] = self.now()

    def run(self, count, order, peer_done, progress):
        signatures, consumed = {}, set()
        pending = []
        final = False
        with ThreadPoolExecutor(max_workers=count) as readers, ThreadPoolExecutor(max_workers=1) as writer:
            while time.monotonic() < self.end:
                final = peer_done()
                began = self.now()
                reports = self.volume.names("reports")
                ready = [n for n in self.volume.names("ready") if ("ready", n) not in consumed]
                requests = [("ready", k) for k in ready] + [("reports", k) for k in reports]
                if self.trace["case"] == "fault":
                    requests.extend(("receipts", n) for n in self.volume.names("receipts")
                                    if ("receipts", n) not in consumed)
                futures = [readers.submit(self.observe, box, key) for box, key in requests]
                held = []
                for future in as_completed(futures):
                    item = future.result()
                    if item is None:
                        continue
                    box, key, value, at = item
                    if box == "reports":
                        log = self.log[key]
                        log.setdefault("first", at)
                        if value["free"] and not value["stopped"]:
                            log.setdefault("offer_seen", at)
                        seq = value["seq"]
                        if log.get("last_seq") != seq:
                            log["updates_observed"] = log.get("updates_observed", 0) + 1
                            log["last_seq"] = seq
                        log["max_gap"] = max(log["max_gap"], at - log.get("last", at))
                        log.update(reads=log["reads"] + 1, last=at)
                        sig = (value["free"], value["stopped"])
                        if signatures.get(key) == sig:
                            continue
                        signatures[key] = sig
                    else:
                        consumed.add((box, key))
                    if order == "scan":
                        held.append(item)
                    else:
                        pending.append(writer.submit(self.decision, item))
                for item in held:
                    pending.append(writer.submit(self.decision, item))
                if order == "scan":
                    # A batch sweep completes its decisions before it starts a new round.
                    for future in pending:
                        future.result()
                    pending = []
                outstanding = []
                for future in pending:
                    if future.done():
                        future.result()
                    else:
                        outstanding.append(future)
                pending = outstanding
                self.sweeps.append(self.now() - began)
                progress(self)
                if final:
                    break
                time.sleep(min(.10, self.trace["heartbeat_s"] / 3))
            for future in pending:
                future.result()
        return dict(sessions=self.log, sweeps_s=self.sweeps, late=self.stale,
                    producer_done_at_final_sweep=final, elapsed_s=self.now())


def distribution(values):
    ordered = sorted(values)
    if not ordered:
        return dict(n=0, first_s=None, p50_s=None, p95_s=None, p99_s=None, last_s=None)
    return dict(n=len(ordered), first_s=round(ordered[0], 6),
                p50_s=round(ordered[(len(ordered) - 1) // 2], 6),
                p95_s=round(ordered[math.ceil(.95 * len(ordered)) - 1], 6),
                p99_s=round(ordered[math.ceil(.99 * len(ordered)) - 1], 6),
                last_s=round(ordered[-1], 6))


def field_metrics(trace, peer, authority, common_clock):
    """Keep the original observations too: early exits and right censoring affect the tails."""
    ps, cs = peer["sessions"], authority["sessions"]
    intervals, overlaps = {}, {}

    def sample(name, start, end):
        if start is None or end is None:
            return
        if end < start:
            overlaps[name] = overlaps.get(name, 0) + 1
        intervals.setdefault(name, []).append(max(0., end - start))

    counts = dict(sessions=len(ps), joined=0, observed=0, planned_offers=0, posted_offers=0,
                  needed=0, completed=0, interrupted_planned=0, claims=0, grants=0, readiness=0,
                  permits=0, starts_visible=0, posted_without_observation=0, planned_without_post=0,
                  reports_published=0, report_versions_observed=0, required_sessions_unseen=0)
    groups = {name: dict(sessions=0, grants=0, missing=0, wait=[], censored_wait=[], poll_gap=[])
              for name in ("survivors", "newcomers", "departures")}
    idle, observed_slots, active = 0., 0, []
    for row in trace["sessions"]:
        sid = row["sid"]
        p, c = ps[sid], cs[sid]
        ends = row["end"] is not None or bool(row.get("cut"))
        name = "departures" if ends else ("newcomers" if row["birth"] or "after_cut" in row else "survivors")
        group = groups[name]
        group["sessions"] += 1
        counts["joined"] += int("joined" in p)
        counts["observed"] += int(bool(c["reads"]))
        counts["required_sessions_unseen"] += int(not ends and not c["reads"])
        counts["reports_published"] += p["seq"]
        counts["report_versions_observed"] += c.get("updates_observed", 0)
        counts["claims"] += len(c["claimed"])
        counts["grants"] += int("grant" in c)
        counts["permits"] += len(c["started"])
        counts["starts_visible"] += len(p["started"])
        counts["readiness"] += sum(p["rank_writes"].values())
        if c["reads"]:
            gap = c["max_gap"]
            if common_clock:
                # Include both ends; a single or absent visit must not look perfectly fair.
                last = min(p.get("cut", peer["elapsed_s"]), authority["elapsed_s"])
                gap = max(gap, c["first"] - p.get("joined", c["first"]), last - c["last"])
            group["poll_gap"].append(gap)
        elif "joined" in p and common_clock:
            group["poll_gap"].append(max(0., p.get("cut", peer["elapsed_s"]) - p["joined"]))
        sample("joined_to_first_read", p.get("joined"), c.get("first") if common_clock else None)
        if row["offer"] is None:
            continue
        counts["planned_offers"] += 1
        counts["posted_offers"] += int("offered" in p)
        counts["planned_without_post"] += int("offered" not in p)
        if ends:
            counts["interrupted_planned"] += row["tasks"]
        else:
            counts["needed"] += row["tasks"]
            counts["completed"] += len(p["started"])
        sample("producer_lag", p.get("offer_due"), p.get("offered"))
        sample("reported_to_observed", p.get("offered"), c.get("offer_seen") if common_clock else None)
        sample("observed_to_durable_grant", c.get("offer_seen"), c.get("grant"))
        sample("waiting_for_writer", c.get("offer_seen"), c.get("decision_began"))
        sample("writing_claims_and_grant", c.get("decision_began"), c.get("grant"))
        sample("report_to_visible_grant", p.get("offered"), p.get("grant_seen"))
        if "offered" in p:
            counts["posted_without_observation"] += int("offer_seen" not in c)
            end = min(p.get("cut", peer["elapsed_s"]), row["end"] if row["end"] is not None else float("inf"))
            if "grant_seen" in p:
                group["grants"] += 1
                group["wait"].append(max(0., p["grant_seen"] - p["offered"]))
            else:
                group["missing"] += 1
                group["censored_wait"].append(max(0., end - p["offered"]))
            for task in range(row["tasks"]):
                key = str(task)
                seen = p["started"].get(key)
                idle += row["ranks"] * max(0., (end if seen is None else seen) - p["offered"])
                observed_slots += row["ranks"]
                departed = "cut" in p or row["end"] is not None and row["end"] <= peer["elapsed_s"]
                resolved = seen if seen is not None else (end if departed else None)
                active.append((p["offered"], resolved))
                sample("offer_due_to_visible_start", p["offer_due"], seen)
                sample("report_to_visible_start", p["offered"], seen)
                sample("ready_to_visible_start", p["ready"].get(key), seen)
                sample("grant_to_ready_observed", c.get("grant"), c.get("all_ready_seen", {}).get(key))
    for group in groups.values():
        for key in ("wait", "censored_wait", "poll_gap"):
            group[key] = distribution(group[key])
    counts["censored_required_tasks"] = counts["needed"] - counts["completed"]
    counts["sessions_unseen"] = counts["sessions"] - counts["observed"]
    last_offer = max((x[0] for x in active), default=None)
    # Departure is an alternative outcome. A task lost with its session is not a lasting backlog.
    backlog = sum(1 for _, resolved in active if resolved is None or resolved > last_offer)
    drain = None
    if active and not counts["censored_required_tasks"] and all(t is not None for _, t in active):
        drain = max(0., max(t for _, t in active) - last_offer)
    timing = {k: distribution(v) for k, v in intervals.items()}
    for k in ("producer_lag", "offer_due_to_visible_start", "reported_to_observed", "observed_to_durable_grant",
              "report_to_visible_grant", "grant_to_ready_observed", "ready_to_visible_start",
              "report_to_visible_start", "joined_to_first_read", "waiting_for_writer", "writing_claims_and_grant"):
        timing.setdefault(k, distribution([]))
    return dict(counts=counts, latency=timing, groups=groups, sweep=distribution(authority["sweeps_s"]),
                grant_at=distribution(c["grant"] for c in cs.values() if "grant" in c),
                claim_at=distribution(t for c in cs.values() for t in c["claimed"].values()),
                visible_start_at=distribution(t for p in ps.values() for t in p["started"].values()),
                last_offer_peer_s=last_offer, backlog_tasks_at_last_offer=backlog,
                drain_after_last_offer_s=drain, observed_eligible_card_seconds=round(idle, 3),
                offered_card_slots=observed_slots, overlapping_publications=overlaps,
                late_received=len(authority["late"]), late_rejected=sum(r["rejected"] for r in authority["late"]))


def utc():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def local_case(path, trace, count, order, budget, progress):
    volume = FieldVolume(path, create=True)
    kind, before = mount_sample(path)
    origin = time.monotonic()
    peer = FieldPeer(volume, trace, origin, origin + budget)
    server = FieldAuthority(volume, trace, origin, origin + budget)

    def status():
        return dict(elapsed_s=round(server.now(), 1), sweeps=len(server.sweeps),
                    offers=sum("offered" in p for p in peer.log.values()),
                    grants=sum("grant" in c for c in server.log.values()),
                    starts=sum(len(p["started"]) for p in peer.log.values()))

    # Monitor outside the EFS pools so a blocked syscall still leaves a local progress report.
    with ThreadPoolExecutor(max_workers=2) as pool:
        producer = pool.submit(peer.run)
        coordinator = pool.submit(server.run, count, order, producer.done, lambda _: None)
        try:
            while not coordinator.done() or not producer.done():
                for future in (producer, coordinator):
                    if future.done():
                        future.result()
                progress(status())
                time.sleep(min(.25, trace["heartbeat_s"]))
            c, p = coordinator.result(), producer.result()
        finally:
            peer.stop.set()
            server.end = min(server.end, time.monotonic())
    elapsed = max(p["elapsed_s"], c["elapsed_s"])
    after = mount_sample(path)[1]
    metrics = field_metrics(trace, p, c, True)
    counts = metrics["counts"]
    complete = p["complete"] and counts["censored_required_tasks"] == 0 and not counts["required_sessions_unseen"]
    if trace["case"] == "fault":
        complete = complete and metrics["late_received"] == metrics["late_rejected"] == 3
    return dict(trace=trace, producer=p, coordinator=c, metrics=metrics, budget_s=budget,
                outcome="complete" if complete else "incomplete", budget_reached=elapsed >= budget,
                elapsed_s=round(elapsed, 4), operations=volume.counters, filesystem=kind,
                nfs_mount_ops={k: after[k] - v for k, v in before.items() if k in after and after[k] >= v})


def trial_id(case, n, threads, order):
    return "{}-{}-{}-c{}".format(case, n, order, threads)


def baseline_score(result):
    metrics = result["metrics"]
    counts = metrics["counts"]
    times = metrics["latency"]
    # Rank coverage first. Among equally complete trials use both grant and start tails.
    loss = counts["censored_required_tasks"] / max(1, counts["needed"])
    tail = 0.
    for key in ("report_to_visible_grant", "report_to_visible_start"):
        row = times[key]
        if not row["n"]:
            return loss, float("inf")
        tail += .25 * (row["p95_s"] + row["last_s"])
    return loss, tail


def baselines(report, n):
    return {r["threads"]: r for r in report["cases"].values()
            if r["trace"]["case"] == "baseline" and r["trace"]["jobs"] == n}


def try_32(rows):
    loss8, t8 = baseline_score(rows[8])
    loss16, t16 = baseline_score(rows[16])
    return loss16 < loss8 or (loss16 == loss8 and t16 < .80 * t8)


def mixed_trials(picks):
    trials = []
    for n in (64, 200):
        first, second = picks[n]
        # Compare policies and read settings on identical inputs at two operating points.
        paired = "spread" if n == 64 else "burst"
        for case in ("heartbeat", "sparse", "spread", "burst", "wide", "singles"):
            trials.append((case, n, first, "stream"))
        for c, order in ((first, "scan"), (second, "stream"), (second, "scan")):
            trials.append((paired, n, c, order))
        for case in (("turnover-1", "turnover-8", "fault") if n == 64 else
                     ("turnover-8", "turnover-25", "drop", "ramp", "fault")):
            trials.append((case, n, first, "stream"))
    return trials


def estimate(report, trace, count, include_housekeeping=False):
    rows = [r for r in report["cases"].values() if r["trace"]["case"] == "baseline"]
    jobs = trace["jobs"]
    unit = 1.   # Seconds per one-task, one-rank session before the first measurement.
    if rows:
        nearest = min(rows, key=lambda r: (r["threads"] != count, abs(r["trace"]["jobs"] - jobs),
                                           abs(r["threads"] - count)))
        done = nearest["metrics"]["counts"]["starts_visible"]
        seconds = nearest.get("stage_elapsed_s", nearest["elapsed_s"]) if include_housekeeping else nearest["elapsed_s"]
        unit = seconds / max(1, done)
    work = sum((1 + row["tasks"] * (2 + row["ranks"])) / 4
               if row["offer"] is not None else .25 for row in trace["sessions"])
    return trace["duration_s"] + work * unit


def save_report(path, data):
    publish(path, encode(data) + b"\n", False)


@contextmanager
def report_lock(path):
    if path.is_symlink():
        raise ValueError("报告应为本机普通文件 " + str(path))
    kind, _ = mount_sample(path.parent.resolve(strict=True))
    if kind in {"nfs", "nfs4", "cifs", "ceph", "lustre", "fuse.sshfs"}:
        raise ValueError("--json 请放在慢机本地磁盘，例如 /var/tmp，当前文件系统为 " + kind)
    lock = path.with_name(path.name + ".lock")
    fd = os.open(str(lock), os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError("另一进程正在写此报告 " + str(path)) from exc
        yield
    finally:
        os.close(fd)  # Keep the stable local lock inode across atomic report replacements.


def scratch_path(root, run, attempt):
    for value in (run, attempt):
        if not isinstance(value, str) or not re.fullmatch("[0-9a-f]{32}", value):
            raise ValueError("临时目录身份无效")
    return root / ("tide-efs-field-" + run + "-" + attempt)


def make_scratch(root, run, attempt, group=False):
    path = scratch_path(root, run, attempt)
    path.mkdir(mode=0o700)
    if group and root.stat().st_mode & stat.S_ISGID:
        path.chmod(0o2700 | (root.stat().st_mode & 0o070))
    publish(path / "owner.json", encode(dict(run=run, attempt=attempt)), True,
            0o640 if group and path.stat().st_mode & stat.S_ISGID else None)
    return path


class UnverifiedScratch(ValueError):
    pass


def clean_scratch(root, run, attempt):
    path = scratch_path(root, run, attempt)
    if path.is_symlink():
        raise UnverifiedScratch("临时目录变成了符号链接 " + str(path))
    if not path.exists():
        return
    marker = path / "owner.json"
    expected = encode(dict(run=run, attempt=attempt))
    if marker.is_symlink() or not marker.is_file() or marker.read_bytes() != expected:
        raise UnverifiedScratch("临时目录归属无法确认，保留供核对 " + str(path))
    # Remove the marker last, so a kill during a long cleanup can be resumed.
    for child in path.iterdir():
        if child == marker:
            continue
        if child.is_symlink() or not child.is_dir():
            child.unlink()
        else:
            shutil.rmtree(str(child))
    marker.unlink()
    path.rmdir()


def field_brief(report):
    def show(v):
        return "-" if v is None else "{:.2f}".format(v)

    for n in FIELD_SIZES:
        c = report["candidates"][str(n)][0]
        r = baselines(report, n)[c]
        m = r["metrics"]
        g, s = (m["latency"][k] for k in ("report_to_visible_grant", "report_to_visible_start"))
        line = "EFS-FIELD n={} c={}/{} start={}/{} grant95/max_s={}/{} start95/max_s={}/{}".format(
            n, c, report["candidates"][str(n)][1], m["counts"]["completed"], m["counts"]["needed"],
            show(g["p95_s"]), show(g["last_s"]), show(s["p95_s"]), show(s["last_s"]))
        if n in (64, 200):
            case = "spread" if n == 64 else "burst"
            def start_tail(case, order):
                row = report["cases"][trial_id(case, n, c, order)]["metrics"]
                return show(row["latency"]["report_to_visible_start"]["p95_s"])
            line += " scan/stream95={}/{} wide/singles95={}/{}".format(
                start_tail(case, "scan"), start_tail(case, "stream"),
                start_tail("wide", "stream"), start_tail("singles", "stream"))
        print(line)
    rows = list(report["cases"].values())
    churn = [r["metrics"] for r in rows if r["trace"]["case"] in ("drop", "ramp", "fault")
             or r["trace"]["case"].startswith("turnover")]
    gaps = [m["groups"][k]["poll_gap"]["last_s"] for m in churn for k in ("survivors", "newcomers")]
    missing = sum(m["counts"]["sessions_unseen"] for m in churn)
    waits = [show(max((m["groups"][group]["wait"]["last_s"] for m in churn
                   if m["groups"][group]["wait"]["n"]), default=None)) for group in ("survivors", "newcomers")]
    failed = [r["id"] for r in rows if r["outcome"] != "complete"]
    print(("EFS-CHURN window_s={} cases={} incomplete={} unseen={} poll_max_s={} "
           "old/new_grant_max_s={}/{} stale={}/{} first_incomplete={}").format(
        report["settings"]["window_s"], len(rows), len(failed), missing, show(max((x for x in gaps if x is not None), default=None)),
        waits[0], waits[1], sum(m["late_rejected"] for m in churn), sum(m["late_received"] for m in churn),
        next(iter(failed), "-")))


def run_field(root, output, window, limit):
    settings = dict(root=str(root), window_s=window, case_budget_s=limit, seed=FIELD_SEED,
                    sizes=list(FIELD_SIZES), read_threads=list(DEFAULT_THREADS), producer_threads=8,
                    rank_worker_threads=8, source_sha256=script_digest())
    with report_lock(output):
        if output.exists():
            report = json.loads(output.read_bytes())
            if (not isinstance(report, dict) or report.get("format") != FIELD_FORMAT
                    or report.get("settings") != settings):
                raise ValueError("已有报告与本脚本、挂载路径或参数不匹配。新测试请用新的 --json 文件")
        else:
            report = dict(format=FIELD_FORMAT, run=uuid.uuid4().hex, settings=settings, created=utc(),
                          source="single_mount_client_simulated_workers", accelerated_time=window < 60.,
                          python=sys.version.split()[0], kernel=os.uname().release, filesystem=mount_sample(root)[0],
                          cases={}, current=None, retries=[], state="running")
            save_report(output, report)
        run = report["run"]
        if report["current"]:
            previous = report["current"]
            try:
                clean_scratch(root, run, previous["attempt"])
            except UnverifiedScratch as exc:
                report.setdefault("preserved", []).append(str(exc))
                print("EFS-PRESERVED " + str(exc), flush=True)
            if previous["stage"] not in report["cases"]:
                report["retries"].append(previous)
            report["current"] = None
            save_report(output, report)
        if report["state"] == "complete":
            field_brief(report)
            return
        print("EFS-RUN run={} window_s={} finished_cases={} report={}".format(
            run, window, len(report["cases"]), output), flush=True)

        def trial(case, n, count, order):
            key = trial_id(case, n, count, order)
            if key in report["cases"]:
                return
            trace = field_trace(case, n, window)
            prediction = estimate(report, trace, count)
            budget = limit or min(7200., max(90., prediction * 4 + 45.))
            attempt = uuid.uuid4().hex
            path = scratch_path(root, run, attempt)
            current = dict(stage=key, attempt=attempt, scratch=str(path), phase="creating",
                           started=utc(), budget_s=round(budget, 3), estimate_s=round(prediction, 1))
            stage_start = time.monotonic()
            report["current"] = current
            save_report(output, report)
            print("EFS-CASE {} budget={:.0f}s dir={}".format(key, budget, path), flush=True)
            last = [time.monotonic()]

            def progress(snapshot):
                if time.monotonic() - last[0] >= 15:
                    current.update(progress=snapshot, updated=utc())
                    save_report(output, report)
                    print("EFS-PROGRESS {} elapsed={}s sweeps={} offers={} grants={} starts={}".format(
                        key, snapshot["elapsed_s"], snapshot["sweeps"], snapshot["offers"],
                        snapshot["grants"], snapshot["starts"]), flush=True)
                    last[0] = time.monotonic()

            try:
                make_scratch(root, run, attempt)
                current["phase"] = "measuring"
                save_report(output, report)
                result = local_case(path, trace, count, order, budget, progress)
                result.update(id=key, threads=count, order=order)
                report["cases"][key] = result
                current["phase"] = "cleaning"
                save_report(output, report)
                print("EFS-CLEAN " + key, flush=True)
                cleaning = time.monotonic()
                clean_scratch(root, run, attempt)
                result.update(cleanup_s=round(time.monotonic() - cleaning, 3),
                              stage_elapsed_s=round(time.monotonic() - stage_start, 3))
                report["current"] = None
                save_report(output, report)
                print("EFS-DONE {} {} {:.1f}s".format(key, result["outcome"], result["elapsed_s"]), flush=True)
            except BaseException as exc:
                current.update(error=type(exc).__name__ + " " + str(exc), updated=utc())
                save_report(output, report)
                raise

        for n in FIELD_SIZES:
            for count in DEFAULT_THREADS:
                trial("baseline", n, count, "stream")
        if try_32(baselines(report, 200)):
            trial("baseline", 200, 32, "stream")
        picks = {}
        for n in FIELD_SIZES:
            rows = baselines(report, n)
            picks[n] = sorted(rows, key=lambda c: (baseline_score(rows[c]), c))[:2]
        report["candidates"] = {str(n): counts for n, counts in picks.items()}
        schedule = mixed_trials(picks)
        remaining = [s for s in schedule if trial_id(*s) not in report["cases"]]
        eta = sum(estimate(report, field_trace(case, n, window), count, include_housekeeping=True)
                  for case, n, count, _ in remaining)
        print("EFS-PLAN candidates={} remaining={} estimate_min={:.1f}".format(
            report["candidates"], len(remaining), eta / 60), flush=True)
        for spec in remaining:
            trial(*spec)
        report.update(state="complete", finished=utc())
        save_report(output, report)
        field_brief(report)


def read_message(path):
    try:
        return json.loads(path.read_bytes())
    except FileNotFoundError:
        return None


def await_message(path, deadline, identity=None):
    while time.monotonic() < deadline:
        value = read_message(path)
        if value is not None:
            if identity is not None and value.get("peer") != identity:
                raise ValueError("现场对端身份不同 " + str(path))
            return value
        time.sleep(.10)
    raise ValueError("等待现场对端超时 " + str(path))


def boot_tag(run):
    try:
        boot = Path("/proc/sys/kernel/random/boot_id").read_bytes().strip()
    except OSError:
        return None
    return hashlib.sha256(run.encode() + boot).hexdigest() if boot else None


def live_peer(path):
    invite = read_message(path / "invitation.json")
    if not invite or invite.get("format") != FIELD_FORMAT or invite.get("source_sha256") != script_digest():
        raise ValueError("请使用同版脚本和本轮 EFS-LIVE-PEER 所给目录")
    owner = dict(run=invite["run"], attempt=invite["attempt"])
    if read_message(path / "owner.json") != owner or scratch_path(path.parent, **owner) != path:
        raise ValueError("双机测量目录身份不同 " + str(path))
    volume = FieldVolume(path)
    peer_id = uuid.uuid4().hex

    def put(name, value):
        publish(path / name, encode(dict(value, peer=peer_id)), True, volume.mode)

    put("joined.json", dict(boot=boot_tag(invite["run"])))
    await_message(path / "go.json", time.monotonic() + invite["wait_s"], peer_id)
    origin = time.monotonic()
    peer = FieldPeer(volume, invite["trace"], origin, origin + invite["budget_s"])
    fs, before = mount_sample(path)
    result = peer.run()
    after = mount_sample(path)[1]
    put("producer.json", dict(measurement=result, complete=result["complete"], operations=volume.counters,
                              filesystem=fs, nfs_mount_ops={k: after[k] - v for k, v in before.items() if k in after}))
    put("done.json", {})
    await_message(path / "seen.json", time.monotonic() + invite["wait_s"], peer_id)
    # This mkdir is the peer's last EFS operation. Its observer may immediately remove the trial.
    (path / ("left-" + peer_id)).mkdir()
    print("EFS-LIVE-PEER-DONE " + peer_id, flush=True)


def script_digest():
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def run_live(root, output, n, threads, window, limit, wait):
    with report_lock(output):
        if output.exists():
            raise ValueError("双机实测请使用新的本地 --json 文件 " + str(output))
        run, attempt = uuid.uuid4().hex, uuid.uuid4().hex
        path = make_scratch(root, run, attempt, group=True)
        trace = field_trace("spread", n, window)
        result = dict(format="tide.efs.live.v1", source="two_processes_independent_clocks",
                      run=run, attempt=attempt, scratch=str(path), trace=trace, threads=threads,
                      source_sha256=script_digest(), budget_s=limit, wait_s=wait, state="waiting", created=utc())
        save_report(output, result)
        volume = FieldVolume(path, create=True)
        invite = dict(format=FIELD_FORMAT, run=run, attempt=attempt, trace=trace, budget_s=limit, wait_s=wait,
                      source_sha256=result["source_sha256"])
        publish(path / "invitation.json", encode(invite), True, volume.mode)
        print("EFS-LIVE-PEER python3 -u {} {} --peer".format(
            shlex.quote(Path(__file__).name), shlex.quote(str(path))), flush=True)
        try:
            joined = await_message(path / "joined.json", time.monotonic() + wait)
            peer_id = joined["peer"]
            if not isinstance(peer_id, str) or not re.fullmatch("[0-9a-f]{32}", peer_id):
                raise ValueError("对端会话编号无效")
            host_boot = boot_tag(run)
            boots = "unknown"
            if host_boot is not None and joined.get("boot") is not None:
                boots = "same" if host_boot == joined["boot"] else "different"
            result.update(peer=peer_id, boot_id_comparison=boots, state="measuring")
            save_report(output, result)
            publish(path / "go.json", encode(dict(peer=peer_id)), True, volume.mode)
            kind, before = mount_sample(path)
            origin = time.monotonic()
            server = FieldAuthority(volume, trace, origin, origin + limit)
            c = server.run(threads, "stream", lambda: (path / "done.json").is_file(), lambda _: None)
            await_message(path / "done.json", time.monotonic() + wait, peer_id)
            p = await_message(path / "producer.json", time.monotonic() + wait, peer_id)
            m = field_metrics(trace, p["measurement"], c, False)
            after = mount_sample(path)[1]
            result.update(producer=p, coordinator=c, metrics=m, operations=volume.counters, filesystem=kind,
                          nfs_mount_ops={k: after[k]-v for k, v in before.items() if k in after},
                          state="acknowledging", outcome="complete" if p["complete"] else "incomplete")
            save_report(output, result)
            publish(path / "seen.json", encode(dict(peer=peer_id)), True, volume.mode)
            deadline = time.monotonic() + wait
            while not (path / ("left-" + peer_id)).is_dir():
                if time.monotonic() >= deadline:
                    raise ValueError("等待对端确认退出超时")
                time.sleep(.10)
            clean_scratch(root, run, attempt)
            result.update(state="complete", finished=utc())
            save_report(output, result)
            print("EFS-LIVE {} boot={} start={}/{} peer_grant95_s={} authority_ready95_s={} peer_start95_s={}".format(
                result["outcome"], boots, m["counts"]["completed"], m["counts"]["needed"],
                m["latency"]["report_to_visible_grant"]["p95_s"], m["latency"]["grant_to_ready_observed"]["p95_s"],
                m["latency"]["ready_to_visible_start"]["p95_s"]), flush=True)
        except BaseException as exc:
            result.update(error=type(exc).__name__ + " " + str(exc), updated=utc())
            save_report(output, result)
            print("双方均已退出后，可清理本轮目录 " + str(path), flush=True)
            raise


def positive_seconds(value):
    n = float(value)
    if not math.isfinite(n) or n <= 0:
        raise argparse.ArgumentTypeError("时间应为有限正秒数")
    return n


def clean_live(root, output):
    with report_lock(output):
        data = read_message(output)
        if not isinstance(data, dict) or data.get("format") != "tide.efs.live.v1":
            raise ValueError("需要本轮双机测量在慢机留下的 --json 报告")
        path = scratch_path(root, data["run"], data["attempt"])
        if str(path) != data.get("scratch"):
            raise ValueError("此挂载目录与双机报告不符 " + str(root))
        clean_scratch(root, data["run"], data["attempt"])
        data["cleaned"] = utc()
        save_report(output, data)
        print("EFS-LIVE-CLEAN " + str(path))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="EFS 上已有的可写目录。--prepared 时给样本目录")
    parser.add_argument("--jobs", type=int, help="状态文件数，默认 200")
    parser.add_argument("--threads", type=threads_arg, help="读取并发度，默认 1,4,8,16")
    parser.add_argument("--json", type=Path, metavar="FILE", help="另存详细结果")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--prepare-only", action="store_true", help="在另一个挂载客户端生成样本并保留")
    modes.add_argument("--prepared", action="store_true", help="只读已生成的样本，在其旁边另建临时目录测写")
    modes.add_argument("--suite", choices=["field"], help="现场负载矩阵，配合慢机本地 --json，同命令可接续")
    modes.add_argument("--live", action="store_true", help="可选双机实测，打印另一台机器的命令")
    modes.add_argument("--peer", action="store_true", help="在另一台挂载机接入双机实测")
    modes.add_argument("--clean-live", action="store_true", help="双方退出后按本地双机报告清理该轮临时目录")
    parser.add_argument("--window", type=positive_seconds, help="动态事件的逻辑一分钟折合的实秒数，默认 60")
    parser.add_argument("--case-budget", type=positive_seconds, help="覆盖每个测量段的秒数预算")
    parser.add_argument("--peer-wait", type=positive_seconds, help="--live 每次握手的等待秒数，默认 300")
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
    if (args.window or args.case_budget) and not (args.suite or args.live):
        parser.error("--window 和 --case-budget 用于 --suite 或 --live")
    if args.peer_wait and not args.live:
        parser.error("--peer-wait 用于 --live")
    if args.suite:
        if args.jobs or args.threads or not args.json:
            parser.error("--suite field 使用固定规模和候选并发，请提供本机 --json 文件")
        return run_field(directory, args.json, args.window or 60., args.case_budget)
    if args.live:
        if not args.json or (args.threads and len(args.threads) != 1):
            parser.error("--live 需要本地 --json，只接受一个读并发度")
        return run_live(directory, args.json, args.jobs or 32, (args.threads or (8,))[0],
                        args.window or 60., args.case_budget or 600., args.peer_wait or 300.)
    if args.peer:
        if args.json or args.jobs or args.threads:
            parser.error("--peer 从邀请读取所有参数")
        return live_peer(directory)
    if args.clean_live:
        if not args.json or args.jobs or args.threads:
            parser.error("--clean-live 需要原双机测量的本地 --json")
        return clean_live(directory, args.json)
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
