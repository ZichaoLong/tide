#!/usr/bin/env python3
"""R4 挂载机只读三行简报。加 --watch 60 时核对同代步号和旧训练版本。"""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re
import time


def read(path, default=None):
    try:
        with path.open("rb") as f:
            return json.load(f)
    except FileNotFoundError:
        return default


def root_here():
    folder = Path(__file__).resolve().parent
    for p in (Path.cwd() / "tide", Path.cwd(), folder, folder / "tide"):
        if (p / "job.py").is_file() and (p / "locations.json").is_file():
            return p
    return Path("./tide")


def digest(key):
    return hashlib.sha256(key.encode()).hexdigest()


def short(key):
    if re.fullmatch(r"[\w.-]{1,24}", key) and key not in (".", ".."):
        return key
    return "t-" + digest(key)[:12]


def summary(state):
    pulse = read(state/"authority/status.json")
    report = read(state/"coordinator-brief.json")
    if not pulse or not report:
        raise ValueError("还没有协调器简报，请核对 --root 并确认服务已启动")
    now = time.time()
    age = round(now-pulse["at"])
    sampled = round(now-report["sampled_at"])
    counts = report["counts"]
    idle, cards = report["idle_chips"], report["visible_chips"]
    percent = f" ({idle/cards:.1%})" if cards else ""
    policy = pulse.get("dispatch") or {}
    outcomes = policy.get("outcomes_15m", {})
    started, missed = outcomes.get("start", 0), outcomes.get("miss", 0)
    blocked = counts.get("blocked", 0)
    if min(age, sampled) < -5:
        action = "检查两台机器的时钟"
    elif max(age, sampled) > 180:
        action = "简报较旧，先核对服务和序号"
    elif blocked:
        action = "查看 job.py errors，其他任务可继续"
    elif counts.get("accepted", 0) == report["total"]:
        action = "当前清单已接受，核对是否还有后续选方"
    elif not cards:
        action = "未见近期卡，查看平台分配和协调器"
    elif missed or idle/cards >= .2:
        action = "复查趋势，持续异常再看 pace"
    else:
        action = "继续观察"
    print(f"{action}  协调器 r{pulse.get('revision','?')} #{pulse['seq']} 距今{age}s  简报距今{sampled}s")
    print(f"实例{report['recent_nodes']} 空卡{idle}/{cards}{percent}  已接受{counts.get('accepted',0)}/{report['total']}"
          f"  账本运行{counts.get('running',0)} 阻塞{blocked}")
    if policy:
        print(f"优先交接 在途{policy['active']}  近15分获准{started} 未成{missed}  近5分失联会话{policy['lost_sessions_5m']}",
              flush=True)
    else:
        print("没有优先交接摘要，请核对协调器版本", flush=True)
    return pulse


def watch(state, attempts, pulse, delay):
    view = state / "view"
    shards = read(view / "batch.json")["shards"]

    def sample(k, generation=None):
        try:
            token = digest(k)
            current = read(view / "tasks" / (token + ".json"), {})
            if current.get("task") != k:
                return None
            g = current["generation"]
            if current["state"] != "running" or generation is not None and g != generation:
                return False
            area = attempts / token / str(g)
            step = read(area / "progress-r0.json", {}).get("step")
            version = read(area / "site-program.json", {}).get("revision")
            return (g, current["owner"], step if type(step) is int else None, version)
        except (OSError, KeyError, TypeError, ValueError, AttributeError):
            return None

    with ThreadPoolExecutor(6) as pool:
        groups = pool.map(lambda i: read(view / f"s{i}/active.json", []), range(shards))
        tasks = sorted({k for group in groups for k in group})
        before = dict(zip(tasks, pool.map(sample, tasks)))
        live = {k: v for k, v in before.items() if v}
        if not live:
            print("没有可复核的运行代次，首读缺证", sum(v is None for v in before.values()))
            return
        print(f"已读{len(live)}项，{delay}秒后再读同代步号", flush=True)
        time.sleep(delay)
        after = dict(zip(live, pool.map(lambda k: sample(k, live[k][0]), live)))
    fleet = read(state / "authority/display.json", {})
    now = time.time()
    counts = Counter(unknown=sum(v is None for v in before.values()))
    old = []
    for key, initial in live.items():
        current = after[key]
        if current is False:
            counts["changed"] += 1
            continue
        if not current:
            counts["unknown"] += 1
            continue
        g, owner, step, rev = current
        if owner != initial[1] or step is None or initial[2] is None or step < initial[2]:
            movement = "unknown"
        else:
            movement = "move" if step > initial[2] else "stable"
        counts[movement] += 1
        counts["no_pin"] += int(rev is None)
        if type(rev) is int and type(pulse.get("revision")) is int and rev < pulse["revision"]:
            host = fleet.get(owner, {})
            recent = 0 <= now-host.get("at", 0) < host.get("lease", 0)
            hint = "近期会话" if recent else "未见近期会话"
            old.append(f"r{rev} {short(key)} g{g} {hint} 步{initial[2] or '?'}→{step or '?'}")
    print(f"同代步号增长{counts['move']} 不变{counts['stable']} 换代或已结束{counts['changed']} "
          f"缺证{counts['unknown']}  旧训练版{len(old)} 未读到版本{counts['no_pin']}")
    for line in old[:3]:
        print(line)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=root_here(), help="含 job.py 的目录")
    parser.add_argument("--watch", type=int, default=0, help="间隔秒数，建议 60。只查活跃索引")
    args = parser.parse_args()
    if args.watch < 0:
        parser.error("--watch 需要非负整数")
    root = args.root.expanduser().resolve()
    loc = read(root / "locations.json", {})
    state = root / loc.get("state", "state")
    attempts = root / loc.get("attempts", state/"attempts")
    pulse = summary(state)
    if args.watch:
        watch(state, attempts, pulse, args.watch)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, TypeError, KeyError, AttributeError) as error:
        raise SystemExit(f"无法读取简报，请核对 --root 和挂载权限。{error}")
