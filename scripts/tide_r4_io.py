#!/usr/bin/env python3
"""挂载机只读查看 R4 检查点排队、运行中保存和已完成训练的计时。"""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
import os
from pathlib import Path
import re
from statistics import median
import time


def read(path):
    with path.open("rb") as stream:
        return json.load(stream)


def optional(path):
    try:
        return read(path)
    except FileNotFoundError:
        return {}


def digest(task):
    return hashlib.sha256(task.encode()).hexdigest()


def seconds(value):
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        raise ValueError("计时无效")
    return value


def distribution(values):
    if not values:
        return "—"
    values = sorted(values)
    return f"{median(values):.2f}/{values[math.ceil(.95 * len(values)) - 1]:.2f}/{values[-1]:.2f}s"


def json_names(folder):
    try:
        return {name for name in os.listdir(folder) if name.endswith(".json")}
    except FileNotFoundError:
        return set()


def read_request(path):
    # Read the timestamp of the same inode as the request, even during acknowledgement.
    try:
        with path.open("rb") as stream:
            request = json.load(stream)
            stamp = os.fstat(stream.fileno()).st_mtime
        if (not isinstance(request, dict) or not isinstance(request.get("task"), str)
                or not isinstance(request.get("owner"), str) or type(request.get("generation")) is not int
                or type(request.get("rank")) is not int):
            return None
        return path.name, request, stamp
    except (OSError, ValueError):
        return None


def read_head(path):
    try:
        head = read(path)
        return head if isinstance(head, dict) else None
    except (OSError, ValueError):
        return None


def modified(path):
    try:
        return path.stat().st_mtime
    except OSError:
        return None


def live_queue(state, pool):
    authority = state / "authority"
    io = authority / "io"
    names = json_names(io / "pending")
    requests = [r for r in pool.map(read_request, [io / "pending" / name for name in names]) if r]
    tasks = sorted({r["task"] for _, r, _ in requests})
    paths = [state / "view/tasks" / (digest(task) + ".json") for task in tasks]
    heads = dict(zip(tasks, pool.map(read_head, paths)))
    display = optional(authority / "display.json")
    pulse = optional(authority / "status.json")
    permits = json_names(io / "permits")
    receipts = json_names(io / "uploaded")
    answered = json_names(io / "answers")
    uploaded = (permits & receipts) - answered
    stamps = list(pool.map(modified, [io / "uploaded" / name for name in uploaded]))
    pending = json_names(io / "pending")
    now = time.time()
    ages = [now - t for t in stamps if t is not None and t <= now]
    waiting = {}
    unreadable = len((pending & names) - {r[0] for r in requests})
    unconfirmed = stale = changed = 0
    for name, request, stamp in requests:
        if name not in pending or name in answered or name in permits or name in receipts:
            continue
        task, owner = request["task"], request["owner"]
        row = heads[task]
        if row is None:
            unreadable += 1
            continue
        if (row.get("task"), row.get("state"), row.get("owner"), row.get("generation")) != (
            task, "running", owner, request["generation"]
        ):
            stale += 1
            continue
        node = display.get(owner)
        if not node or not 0 <= now - node["at"] < node["lease"]:
            unconfirmed += 1
            continue
        key = (task, request["generation"], request["rank"])
        if key in waiting or stamp > now:
            changed += 1
            continue
        waiting[key] = now - stamp
    return dict(
        at=now, pulse=pulse, pending=len(pending), permitted=len(permits),
        uploaded=len(uploaded), ages=ages, waiting=list(waiting.values()), unreadable=unreadable,
        tasks=len({key[0] for key in waiting}), unconfirmed=unconfirmed, stale=stale,
        changed=changed + len(pending - names) + len(uploaded) - len(ages),
    )


def show_live(queue):
    pulse = queue["pulse"]
    now = queue["at"]
    stamp = time.strftime("%H:%M:%S", time.localtime(now))
    heartbeat = f"协调器 r{pulse.get('revision', '?')} 采样距今 {now - pulse['at']:.1f}s" if pulse else "协调器未采样"
    limit = pulse.get("io_slots") or ("不限" if pulse else "?")
    after_upload = f"  上传后未见答复最长约 {max(queue['ages']):.2f}s" if queue["ages"] else ""
    print(f"现场 {stamp}  {heartbeat}  请求 {queue['pending']}  许可 {queue['permitted']}/{limit}"
          f"（其中已上传 {queue['uploaded']}）{after_upload}")
    counters = (("会话待核", "unconfirmed"), ("代次不符", "stale"), ("读不到", "unreadable"),
                ("采样变化或时钟异常", "changed"))
    notes = "".join(f"  {text} {queue[key]}" for text, key in counters if queue[key])
    print(f"等许可 {len(queue['waiting'])} rank / {queue['tasks']} 项  "
          f"已等中位/P95/最长约 {distribution(queue['waiting'])}{notes}", flush=True)


def training_meter(metric, step):
    if metric["rank"] != 0 or metric["last_step"] != step or metric["scope"] != "global":
        raise ValueError("训练计时与保存步不符")
    return seconds(metric["seconds"])


def finished(area, row):
    result = read(area / "result-r0.json")
    if result["schema"] != "tide.r4.training.v1" or result["checkpoint"]["generation"] != row["generation"]:
        raise ValueError("结果与接受代次不符")
    usage = result["resources"]
    ranks, world = usage["ranks"], usage["world"]
    if world < 1 or len(ranks) != world or any(r["rank"] != i for i, r in enumerate(ranks)):
        raise ValueError("rank 计时不齐")
    # resources.train_seconds also includes parent/resumed prefixes. The final meter
    # starts at zero in this generation and already uses the group MAX at every step.
    metric = read(area / "metrics/final-r0.json")
    if metric["steps"] == 0:
        return None
    train = training_meter(metric, result["steps"])
    work = [rank["train_work"] for rank in ranks]
    calls = work[0]["successful_checkpoint_calls"]
    if type(calls) is not int or calls < 1 or any(w["successful_checkpoint_calls"] != calls for w in work):
        raise ValueError("各 rank 保存次数不符")
    return dict(train=train * world, evaluation=sum(seconds(r["eval_seconds"]) for r in ranks),
                save=sum(seconds(w["checkpoint_seconds"]) for w in work), calls=calls * world,
                groups=calls, blob_bytes=sum(w["checkpoint_blob_bytes"] for w in work))


def rolling(area, row, since, now):
    # A worker writes its meter before asking for a permit. The coordinator publishes
    # complete.json only after the last rank has uploaded. Never open a tensor file.
    directory = area / "checkpoints"
    try:
        steps = sorted((int(name) for name in os.listdir(directory) if name.isdecimal()), reverse=True)
    except FileNotFoundError:
        return None
    for step in steps:
        manifest = directory / str(step) / "complete.json"
        try:
            stamp = manifest.stat().st_mtime
        except FileNotFoundError:
            continue
        if not since <= stamp <= now:
            continue
        group = read(manifest)
        world = group["world"]
        if (group["generation"] != row["generation"] or group["step"] != step or world < 1
                or len(group["ranks"]) != world or group["variant"] != row["variant"]):
            raise ValueError("整组清单与运行代次不符")
        meters = area / "metrics"
        current = meters / f"{step}-r0.json"
        elapsed = seconds(stamp - current.stat().st_mtime)
        metric = read(current)
        if metric["steps"] == 0:
            return None
        train = training_meter(metric, step)
        # Metrics survive pruning of older checkpoint blobs. Compare two saves of
        # this generation, or use its initial training interval for the first save.
        matches = (re.fullmatch(r"(\d+)-r0\.json", name) for name in os.listdir(meters))
        previous = max((int(m[1]) for m in matches if m and int(m[1]) < step), default=None)
        if previous is not None:
            train = seconds(train - training_meter(read(meters / f"{previous}-r0.json"), previous))
        if train > 0:
            return dict(train=train * world, save=elapsed * world, elapsed=elapsed)
        return None
    return None


def measure(path, attempts, since, now):
    try:
        row = read(path)
        state = row["state"]
        if state not in ("running", "accepted"):
            return None
        if state == "accepted" and not since <= row.get("finished_at", row["at"]) <= now:
            return None
        if path.stem != digest(row["task"]) or row["generation"] < 1:
            raise ValueError("任务或代次不符")
        area = attempts / path.stem / str(row["generation"])
        if state == "accepted":
            value = finished(area, row)
        else:
            value = rolling(area, row, since, now)
        if value is None:
            return None
        return state, row["task"].startswith(("probe-", "restore-")), value
    except (OSError, ValueError, TypeError, KeyError, IndexError, AttributeError) as error:
        return "error", False, f"{path.stem[:12]} {error}"


def show_timings(state, attempts, pool, now, minutes):
    since = now - minutes * 60
    groups = defaultdict(list)
    errors = []
    paths = sorted((state / "view/tasks").glob("*.json"))
    if not paths:
        raise ValueError("未找到已发布的任务视图")
    for item in pool.map(lambda path: measure(path, attempts, since, now), paths):
        if item:
            kind, probe, value = item
            if kind == "error":
                errors.append(value)
            else:
                groups[kind, probe].append(value)
    print(f"最近 {minutes} 分钟  按 rank·秒合计")
    for probe in (False, True):
        label = "首测/恢复" if probe else "训练"
        live = groups["running", probe]
        done = groups["accepted", probe]
        if probe and not (live or done):
            continue
        if live:
            total = sum(v["train"] + v["save"] for v in live)
            share = 100 * sum(v["save"] for v in live) / total
            print(f"  {label}中 {len(live)} 项各取最近一次完整保存  发布中位/P95/最长约 "
                  f"{distribution([v['elapsed'] for v in live])}  保存占训练加发布约 {share:.1f}%")
        else:
            print(f"  {label}中暂无可估算的完整保存")
        if done:
            sums = Counter()
            for record in done:
                sums.update(record)
            total = sums["train"] + sums["evaluation"] + sums["save"]
            if total <= 0:
                print(f"  {label}已接受代次的总计时为零，占比未知")
                continue
            print(f"  {label}已接受 {len(done)} 项  本代训练 {100*sums['train']/total:.1f}%"
                  f"  评估 {100*sums['evaluation']/total:.1f}%  保存 {100*sums['save']/total:.1f}%"
                  f"  每 rank 每次平均 {sums['save']/sums['calls']:.2f}s"
                  f"  保存 {sums['groups']} 组，平均 {sums['blob_bytes']/sums['groups']/2**20:.1f} MiB/组")
        else:
            print(f"  {label}暂无含训练步的已接受代次计时")
    if errors:
        print(f"  缺测或读取变化 {len(errors)} 项  首例 {errors[0]}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent, help="job.py 所在目录")
    parser.add_argument("--minutes", type=int, default=30, help="保存发布时间及任务接受时间的回看分钟数")
    parser.add_argument("--live", action="store_true", help="只查当前许可和排队，跳过全批计时")
    args = parser.parse_args()
    if args.minutes <= 0:
        parser.error("--minutes 需要正整数")
    try:
        root = args.root.resolve()
        locations = optional(root / "locations.json")
        state = (root / locations.get("state", "state")).resolve()
        attempts = root / locations["attempts"] if locations.get("attempts") else state / "attempts"
        if not (state / "view/batch.json").is_file():
            raise ValueError(f"{state} 缺少本批视图，请用 --root 指定 R4 的 job.py 所在目录")
        with ThreadPoolExecutor(max_workers=8) as pool:
            queue = live_queue(state, pool)
            show_live(queue)
            if not args.live:
                show_timings(state, attempts, pool, queue["at"], args.minutes)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.exit(1, f"R4 IO 读取失败  {exc}\n")


if __name__ == "__main__":
    main()
