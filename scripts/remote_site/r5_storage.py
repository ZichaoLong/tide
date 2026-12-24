"""Bounded footprint estimates and observations of independently authorized cleanup."""

from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from itertools import islice
import json
import math
import os
from pathlib import Path
import stat
import sys
import time

from runqlib.shared_io import atomic_json
if __package__:
    from .task_codes import short_code
else:
    from task_codes import short_code

GIB = 2**30
DEFAULT_QUOTA = 2_000_000_000_000
LIVE = {"running", "claimed", "handover"}
ERRORS = (OSError, KeyError, ValueError, TypeError, IndexError, AttributeError, OverflowError)
LIMIT = 16
PROBES = 3


def read(path, limit=2**20):
    try:
        with path.open("rb") as f:
            data = f.read(limit + 1)
    except FileNotFoundError:
        return {}
    if len(data) > limit:
        raise ValueError("容量记录超长")
    return json.loads(data)


def payload_bytes(ranks):
    return sum({r["sha256"]: r["bytes"] for r in ranks}.values())


def filesizes(folder, deadline, *, limit=64, sample=None):
    """Bound directory entries and remote stats separately. No symlink traversal."""
    seen = total = measured = 0
    try:
        it = os.scandir(folder)
    except FileNotFoundError:
        return 0
    with it:
        for i, entry in enumerate(it):
            if i >= limit or time.monotonic() > deadline:
                raise TimeoutError("容量抽查超过预算")
            if sample and measured >= sample:
                seen += 1
                continue
            info = entry.stat(follow_symlinks=False)
            if stat.S_ISREG(info.st_mode):
                measured += 1
                total += info.st_size
                seen += 1
    return round(total * seen / max(measured, 1))


def inspect(area, g, deadline):
    """A bounded spot check. Never interpret a torn listing as a complete observation."""
    sizes = {}
    residue = 0
    reclaimed = 0
    try:
        it = os.scandir(area / "checkpoints")
    except FileNotFoundError:
        it = None
    if it is not None:
        with it:
            for i, entry in enumerate(it):
                if i >= 12 or time.monotonic() > deadline:
                    raise TimeoutError("容量抽查超过预算")
                if not entry.is_dir(follow_symlinks=False):
                    continue
                folder = Path(entry.path)
                m = read(folder / "complete.json", 65536) if entry.name.isdecimal() else {}
                if not m:
                    residue += filesizes(folder, deadline)
                    continue
                if (m["generation"] != g or str(m["step"]) != entry.name
                        or len(m["ranks"]) != m["world"] or not m["world"]
                        or any(type(r["bytes"]) is not int or r["bytes"] < 0 for r in m["ranks"])):
                    raise ValueError("抽查检查点身份不符")
                size = payload_bytes(m["ranks"])
                if read(folder/"history.json").get("state") == "retired":
                    # Preserve the receipt for ancestry; an interrupted unlink
                    # can still occupy space until the next recovery pass.
                    left = 0
                    for name in {r["sha256"] for r in m["ranks"]}:
                        if len(name) != 64 or any(c not in "0123456789abcdef" for c in name):
                            raise ValueError("无效分片名")
                        try:
                            left += (folder/name).lstat().st_size
                        except FileNotFoundError:
                            pass
                    reclaimed += max(0, size-left)
                    residue += left
                    continue
                sizes[m["step"]] = size
    residue += filesizes(area / "staging", deadline)
    other = filesizes(area, deadline) + filesizes(area / "metrics", deadline, limit=8192, sample=6)
    return dict(step=max(sizes, default=0), groups=len(sizes), bytes=sum(sizes.values()),
                extra=other, residue=residue, reclaimed=reclaimed)


def installed(root, state):
    """Count each installed program once. 'current' is an alias, never a second copy."""
    def package(folder):
        manifest = folder / "site-release.json"
        return manifest.stat().st_size + sum(x["bytes"] for x in read(manifest)["files"].values())
    total = package(root / "base")
    with os.scandir(root / "programs") as programs:
        for entry in islice(programs, 64):
            if len(entry.name) == 64 and entry.is_dir(follow_symlinks=False):
                total += package(Path(entry.path))
    for path in [root / n for n in ("job.py", "tide-io.py", "tide-now.py", "tide-perms.py",
                                    "tide-service.py", "tide-return.pyz", "开跑.md")] + [state / "workload.json"]:
        try:
            total += path.stat().st_size
        except FileNotFoundError:
            pass
    return total


def volumes(root, state):
    result = {}
    for name, folder in (("程序", root), ("状态", state), ("检查点", state/"attempts")):
        try:
            try:
                key = folder.stat().st_dev
            except FileNotFoundError:
                # Cold start with the default layout. A broken alias, however,
                # is not evidence that the volume is the same as its parent.
                if folder != state/"attempts" or folder.is_symlink():
                    raise
                key = state.stat().st_dev
                folder = state
            if key not in result:
                v = os.statvfs(folder)
                result[key] = dict(names=[], free=v.f_bavail * v.f_frsize)
            result[key]["names"].append(name)
        except OSError:
            result[name] = dict(names=[name], free=None)
    return list(result.values())


def record(row, note, g, now):
    """Accept absolute publisher readings. Replay, missed publications and late I/O are harmless."""
    if (not isinstance(note, dict) or note.get("generation") != g
            or any(type(note.get(k)) is not int or note[k] < 0 for k in ("bytes", "step", "groups", "unknown"))
            or note["unknown"] or not note["groups"] or note["step"] < row.get("step", 0)):
        return False
    if note["step"] > row.get("step", -1):
        row.update(step=note["step"], groups=note["groups"], bytes=note["bytes"])
    row["observed"] = now
    return True


def reference(root):
    limit = read(root / "storage-limit.json").get("bytes", DEFAULT_QUOTA)
    if type(limit) is not int or limit <= 0:
        raise ValueError("参考配额无效，使用 storage --quota-gib 重新设置")
    return limit


def level(total, limit):
    return ("观察", "关注增长", "检查余量", "紧急核对配额")[sum(total >= limit*x for x in (.70,.85,.95))]


def change(value):
    return "待积累" if value is None else f"{value/GIB:+.1f}"


def brief(s):
    return (f"磁盘估算 {s['total']/GIB:.1f}/参考{s['quota']/GIB:.1f} GiB  历史代{s['history']/GIB:.1f}"
            f"  已回收{s.get('reclaimed', 0)/GIB:.1f}"
            f"  24h {change(s['delta24'])}  已观测{s['known']}/{s['attempts']}代  {s['level']}")


def trend(series, now, total, history, older):
    # Keep one sample per quarter hour for seven days, including the first observation.
    if not series or now//900 > series[-1][0]//900:
        series.append([now, total, history, older])
    del series[:-673]
    def delta(hours):
        target = now - hours*3600
        for stamp, value, *_ in reversed(series):
            if stamp <= target:
                return total - value if target-stamp <= 1800 else None
    return delta(6), delta(24)


def report(tasks, heads, rows, series, now, base, quota):
    totals = Counter()
    groups = defaultdict(Counter)
    largest, remains = [], []
    extras = []
    for key, head in heads.items():
        cohort, size, last_step = tasks[key]
        g, mode, revision, restore, restore_step = head
        totals["revisions"] += revision
        task = Counter()
        saved = 0
        for gen in range(g, 0, -1):
            row = rows.get(key, {}).get(str(gen), {})
            current = gen == g
            known = "bytes" in row
            value = row.get("bytes", 0)
            # Do not charge a queued claim for two saves. Only infer groups for
            # an accepted endpoint or an explicit source not yet observed.
            estimate = 0
            if current and mode == "accepted" and row.get("step", -1) < last_step:
                estimate = max(0, size * min(2, last_step) - value)
                known = False
            task["reclaimed"] += row.get("reclaimed", 0)
            source_step = max(0 if row.get("reclaimed") else row.get("source_step", 0),
                              restore_step if gen == restore else 0)
            if row.get("step", 0) < source_step:
                estimate = max(estimate, size - value)
                known = False
            if known and not row.get("closed") and (not current or mode not in LIVE or now-row["observed"] > 600):
                known = False
            task["known"] += int(known)
            task["attempts"] += 1
            task["inferred"] += estimate
            task["checkpoints"] += value + estimate
            if not current:
                task["history"] += value + estimate
            if row.get("groups"):
                saved += 1
                if saved > 2:
                    task["older"] += value
            if "extra" in row:
                extras.append(row["extra"])
            if row.get("residue"):
                task["residue"] += row["residue"]
                remains.append((row["residue"], short_code(key), gen))
        if g:
            largest.append((task["checkpoints"], short_code(key), g, saved, task["older"]))
        totals.update(task)
        groups[cohort].update(task)
    # Samples include rank logs, result receipts and metrics. Estimate journal,
    # views and small coordination records separately at a few KiB per record.
    other = (round(sum(extras) / len(extras)) if extras else 65536) * totals["attempts"]
    other += 4096 * (totals["revisions"] + len(tasks) + 2 * totals["attempts"])
    total = base + totals["checkpoints"] + totals["residue"] + other
    d6, d24 = trend(series, now, total, totals["history"], totals["older"])
    return dict(at=now, total=total, quota=quota, level=level(total, quota), base=base, other=other,
                samples=len(extras), groups=groups, delta6=d6, delta24=d24,
                largest=sorted(largest, reverse=True)[:8], remains=sorted(remains, reverse=True)[:6],
                oldest=sorted(largest, key=lambda x:x[4], reverse=True)[:6],
                frequent=sorted(largest, key=lambda x:x[2], reverse=True)[:4],
                **{k:totals[k] for k in ("checkpoints","history","older","reclaimed","inferred","attempts","known","residue")})


def snapshot(journal, hints):
    """Detach a small input on the writer. No filesystem operations on this path."""
    tasks, heads = {}, {}
    for key, task in journal.config["tasks"].items():
        meta = task["metadata"]["r4"]
        case = meta["case"]
        tasks[key] = (meta.get("cohort") or meta.get("family") or "?",
                      hints.shard_bytes.get(case["model_id"], 12 * meta.get("full_parameters", 0)),
                      case["target_tokens"] // case["update_tokens"])
        head = journal.cache.get(key, {})
        cp = head.get("checkpoint") or {}
        source = int(Path(cp["manifest"]).parts[-4]) if cp.get("manifest") else 0
        heads[key] = (head.get("generation", 0), head.get("state", "pending"),
                      head.get("revision", 0), source, cp.get("step", 0))
    return tasks, heads, hints.retained.copy()


class Storage:
    """One bounded background job. Never enqueue work behind a slow read."""

    def __init__(self, root, journal, *, collector=None):
        self.root, self.state = root, journal.path
        self.journal = journal
        self.collector = collector
        self.area = self.state / "authority"
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="r5-storage")
        self.future = self.rows = None
        self.next = self.refresh = self.persist = 0

    def close(self):
        self.pool.shutdown(wait=True, cancel_futures=True)
        if self.collector:
            self.collector.close()

    def sample(self, hints):
        now = round(time.time())
        if now < self.next or self.future and not self.future.done():
            return
        self.next = now + 30
        if self.future and self.future.exception():
            print("SITE 容量采样延迟", self.future.exception(), file=sys.stderr, flush=True)
        args = snapshot(self.journal, hints)
        self.future = self.pool.submit(self.update, now, *args, self.journal.cache.copy() if self.collector else None)
        hints.retained.clear()

    def update(self, now, tasks, heads, observations, grants=None):
        if self.rows is None:
            try:
                cache = read(self.area / "storage-index.json", 64*2**20)
            except (TypeError, ValueError):
                cache = {}
            valid = (isinstance(cache, dict) and cache.get("batch") == self.journal.identity
                     and isinstance(cache.get("rows"), dict) and isinstance(cache.get("series"), list))
            self.rows = cache["rows"] if valid else {}
            self.series = cache["series"] if valid else []
        cleanup = {}
        if self.collector and grants is not None:
            cleanup = self.collector.poll(grants, paused=(self.area/"pause-history").exists())
            cleanup["examples"] = [[short_code(k), reason] for k, reason in
                                   islice(self.collector.errors.items(), 6)]
            for (key, g), result in self.collector.changes.items():
                row = self.rows.setdefault(key, {}).setdefault(str(g), {})
                if result["reclaimed"] < row.get("reclaimed", 0):
                    continue
                # Do not let a transient empty listing erase previously seen
                # weights without an equal increase in retired bytes.
                if result["bytes"] + result["reclaimed"] < row.get("bytes", 0) + row.get("reclaimed", 0):
                    continue
                residue = max(0, row.get("residue", 0) - result["temporary"])
                row.update(result, closed=True, observed=now, residue=residue)
                self.persist = 0
            self.collector.changes.clear()
        if now >= self.refresh:
            self.base = installed(self.root, self.state)
            self.volumes = volumes(self.root, self.state)
            self.refresh = now + 300
        for (key, g), note in observations.items():
            if key in heads and 0 < g <= heads[key][0]:
                row = self.rows.setdefault(key, {}).setdefault(str(g), {})
                if not row.get("closed"):
                    record(row, note, g, now)
        fast, probes = [], []
        for key, (last, mode, _, source, source_step) in heads.items():
            for g in range(1, last+1):
                row = self.rows.setdefault(key, {}).setdefault(str(g), {})
                live = last == g and mode in LIVE
                if g == source:
                    row["source_step"] = source_step
                if not live and not row.get("closed") and now-row.get("read", -300) >= 300:
                    fast.append((row.get("read", 0), key, g))
                # Prefer failures, large sources and unknown old attempts. Periodically
                # rotate through the rest, even when new work keeps arriving.
                due = row.get("probe", 0)
                if due and now-due < (3600 if row.get("closed") else 300):
                    continue
                priority = (not live and not row.get("closed")) or g == source or mode == "blocked"
                probes.append((due, not priority, -tasks[key][1], key, g, live))
        deadline = time.monotonic() + 15
        failed = 0
        for _, key, g in sorted(fast)[:LIMIT]:
            if time.monotonic() > deadline:
                break
            row = self.rows[key][str(g)]
            row["read"] = now
            try:
                area = self.journal.attempt(dict(task=key, generation=g))
                note = read(area / "metrics/io-r0.json", 65536)
                if record(row, note.get("retained"), g, now):
                    row["closed"] = True
            except ERRORS:
                failed += 1
        ordered = sorted(probes)
        if ordered:
            # One fair slot by last attempt even in a long burst of failed jobs.
            first = min(ordered, key=lambda x:(x[0],x[3],x[4]))
            ordered.remove(first)
            ordered.insert(0, first)
        for _, _, _, key, g, live in ordered[:PROBES]:
            if time.monotonic() > deadline:
                break
            row = self.rows[key][str(g)]
            row["probe"] = now
            try:
                area = self.journal.attempt(dict(task=key, generation=g))
                sample = inspect(area, g, min(deadline, time.monotonic()+5))
                if sample["reclaimed"] < row.get("reclaimed", 0):
                    continue
                if not sample["reclaimed"] and (sample["step"] < row.get("step", 0) or
                        sample["step"] == row.get("step") and sample["groups"] < row.get("groups", 0)):
                    continue
                # An absent directory may just be a delayed publication. Give an
                # empty closed attempt two observations before accounting it as zero.
                if not live and not sample["groups"] and not row.get("empty"):
                    row.update(empty=True, residue=sample["residue"], extra=sample["extra"])
                    continue
                row.update(sample, observed=now, closed=not live)
            except ERRORS:
                failed += 1
        summary = report(tasks, heads, self.rows, self.series, now, self.base, reference(self.root))
        summary.update(volumes=self.volumes, volume_at=self.refresh-300, failures=failed,
                       brief=brief(summary), series=self.series, cleanup=cleanup)
        if cleanup.get("paused") or cleanup.get("failures"):
            summary["brief"] += "  回收已暂停" if cleanup["paused"] else f"  回收异常{cleanup['failures']}项"
        if now >= self.persist:
            atomic_json(self.area / "storage-index.json", dict(batch=self.journal.identity,
                        rows=self.rows, series=self.series))
            self.persist = now + 120
        atomic_json(self.area / "storage.json", summary)


def compact(state):
    """Only site-wide numeric observations. No host paths, logs or per-attempt index."""
    try:
        s = read(state / "authority/storage.json")
        if s:
            fields = ("at total quota base other samples attempts known inferred checkpoints history older "
                      "residue delta6 delta24 failures groups").split()
            return dict({k:s[k] for k in fields}, reclaimed=s.get("reclaimed", 0),
                        cleanup_failures=s.get("cleanup",{}).get("failures",0), series=s["series"][::4])
    except ERRORS:
        pass
    return {}


def display(root, state, *, detail=False, quota=None, as_json=False):
    if quota is not None:
        if not math.isfinite(quota) or not 1 <= quota <= 2**30:
            raise ValueError("--quota-gib 需要至少 1 GiB 的有限参考值")
        atomic_json(root / "storage-limit.json", dict(bytes=round(quota*GIB)))
    limit = reference(root)
    s = read(state / "authority/storage.json")
    if not s:
        if as_json:
            print(json.dumps(dict(quota=limit, at=None)))
        else:
            print(f"参考配额 {limit/GIB:.1f} GiB  等待协调器首次采样，尚无项目估算")
        return
    age = round(time.time() - s["at"])
    s.update(quota=limit, level=level(s["total"], limit), age=age)
    s["brief"] = brief(s)
    if as_json:
        print(json.dumps(s, ensure_ascii=False))
        return
    print(s["brief"], f"  参考配额占比 {s['total']/limit:.1%}  距采样{age}s",
          "读数较旧" if age > 180 or age < -5 else "")
    print(f"检查点 {s['checkpoints']/GIB:.2f} GiB  当前代 {(s['checkpoints']-s['history'])/GIB:.2f}"
          f"  历史代 {s['history']/GIB:.2f}  其中最近两个有保存的代次之外 {s['older']/GIB:.2f}")
    if s.get("cleanup"):
        c = s["cleanup"]
        print("跨代回收", "已暂停" if c["paused"] else "已启用",
              f"待核对{c['pending']}项  处理中{c['active']}项  异常{c['failures']}项  已回收权重 {s['reclaimed']/GIB:.2f} GiB")
    print(f"安装与清单 {s['base']/GIB:.2f} GiB  日志/指标/账本约 {s['other']/GIB:.2f}"
          f"  抽查见临时及未完成 {s['residue']/GIB:.2f}  6h {change(s['delta6'])}  24h {change(s['delta24'])}")
    for v in s["volumes"]:
        free = "未知" if v["free"] is None else f"{v['free']/GIB:.1f} GiB"
        print("/".join(v["names"]), "卷可用", free, f"  采样于{age+s['at']-s['volume_at']}s前  账号实际余量以平台为准")
    print(f"缺读数 {s['attempts']-s['known']} 代  已含推算 {s['inferred']/GIB:.2f} GiB"
          f"  杂项样本 {s['samples']}  本轮抽查异常 {s['failures']}  未登记的文件另计")
    if detail:
        for task, kind in s.get("cleanup", {}).get("examples", []):
            print(f"回收稍后重试 {task}  {kind}  详见协调器日志")
        for name, row in sorted(s["groups"].items()):
            print(f"{name}  检查点 {row.get('checkpoints',0)/GIB:.2f} GiB"
                  f"  历史代 {row.get('history',0)/GIB:.2f}  观测 {row.get('known',0)}/{row.get('attempts',0)} 代")
        for size, name, g, saved, older in s["largest"]:
            print(f"大项 {name}  {size/2**20:.1f} MiB  到第{g}代  见完整保存{saved}代")
        for _, name, _, _, older in s["oldest"]:
            if older:
                print(f"较早保存 {name}  {older/2**20:.1f} MiB  需先核对恢复链")
        for _, name, g, saved, _ in s["frequent"]:
            if g > 2:
                print(f"多代 {name}  到第{g}代  见完整保存{saved}代")
        for size, name, g in s["remains"]:
            print(f"临时或未完成 {name} g{g}  {size/2**20:.1f} MiB")
