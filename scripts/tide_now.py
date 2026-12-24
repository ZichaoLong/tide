#!/usr/bin/env python3
"""挂载机只读简报。--watch 60 核对同代步号和版本，--audit 查让卡后是否接上。"""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re
import sys
import time

if __package__:
    from .remote_site.panel_table import capacity_cells, hardware_rows, items, table
elif (Path(__file__).parent / "current" / "panel_table.py").is_file():
    sys.dont_write_bytecode = True
    from current.panel_table import capacity_cells, hardware_rows, items, table
else:
    from remote_site.panel_table import capacity_cells, hardware_rows, items, table


def read(path, default=None):
    try:
        with path.open("rb") as f:
            return json.load(f)
    except FileNotFoundError:
        return default


def root_here():
    folder = Path(__file__).resolve().parent
    for p in (folder, Path.cwd(), Path.cwd() / "tide", folder / "tide"):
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
        action = "简报较旧，核对服务"
    elif blocked:
        action = "查看 job.py errors"
    elif counts.get("accepted", 0) == report["total"]:
        action = "清单已接受，核对选方"
    elif not cards:
        action = "未见卡，查分配和服务"
    elif missed or idle/cards >= .2:
        action = "复查趋势，必要时看 pace"
    else:
        action = "继续观察"
    saved = read(state/"site-brief.json", {}) or {}
    checks = saved.get("probes") or {}
    rows = [
        ("协调器", f"r{pulse.get('revision','?')} #{pulse['seq']}", f"心跳距今 {age}s",
         f"简报距今 {sampled}s", action),
        ("全站", f"实例 {report['recent_nodes']}", f"空卡 {idle}/{cards}{percent}",
         f"已接受 {counts.get('accepted',0)}/{report['total']}", f"账本运行 {counts.get('running',0)}  阻塞 {blocked}"),
    ]
    if policy:
        rows.append(("优先交接", f"在途 {policy['active']}", f"近15分获准{started} 未成{missed}",
                     f"近5分失联会话 {policy['lost_sessions_5m']}", ""))
    else:
        rows.append(("优先交接", "无摘要", "核对协调器版本", "", ""))
    if checks.get("total") and checks.get("restored") != checks["total"]:
        rows.append(("首测", "", f"探针 {checks['probe']}/{checks['total']}",
                     f"恢复 {checks['restored']}/{checks['total']}", ""))
    cap = saved.get("capacity")
    if cap and (cap["events"] or cap["exhausted"]):
        rows.append(capacity_cells(cap))
    resize = pulse.get("resize") or {}
    if resize:
        totals = resize.get("totals", {})
        active = resize.get("active", {})
        moves = sum(r.get("mode") == "relocate" for r in active.values())
        trials = sum(r.get("mode") == "trial" for r in active.values())
        preparing = [r for r in active.values() if r.get("preparing")]
        rows.append(("扩卡", f"推进 {totals.get('progress',0)}",
                     f"在途 {len(active)-moves-trials-len(preparing)}" if resize.get("enabled") else "已停",
                     f"其中原地 {totals.get('local_progress',0)} 整理后 {totals.get('compact_progress',0)}",
                     f"等宽接续 {totals.get('relocate_progress',0)} 在途 {moves}"))
        focus = read(state/"authority/research-progress.json", {})
        fresh = -5 <= now-focus.get("at",0) <= 180
        if fresh and focus.get("hardware"):
            rows.extend(hardware_rows(focus["hardware"]))
        reasons = resize.get("reasons", {})
        if "advanced" in resize:
            joint = resize.get("joint") or {}
            prefix = "增强" if resize["advanced"] else "基础"
            decision = (f"联合比较 {joint['candidates']} 项" if joint.get("reason")=="joint" else
                        "预算到限，逐项判断" if joint.get("reason")=="budget" else "逐项判断")
            waiting = sum(v=="capacity_trial_in_progress" for v in focus.get("waiting",{}).values())
            supply = resize.get("supply") or {}
            if supply and -5 <= now - supply["at"] <= 90:
                modes = {"abundant":"充裕", "scarce":"紧张", "balanced":"均衡"}
                prefix += " " + "/".join(sorted({modes[c["mode"]] for c in supply["classes"].values()}))
                decision = f'匹配 {supply["matched"]}/{supply["ready"]} 待派' if supply["complete"] else "匹配缺测"
            rows.append(("调度", prefix, decision,
                         f"同档首测受限 {waiting}" if fresh else "首测等待缺测",
                         f"累计追加首测 {(policy or {}).get('extensions',0)}"))
        if "prepare" in resize and (preparing or totals.get("prepared") or totals.get("trial")):
            enabled = resize["prepare"] and resize.get("advanced") and resize.get("enabled")
            rows.append(("整组准备" if enabled else "准备已停",
                         f"等自然结束 {sum(r['phase']=='waiting' for r in preparing)}",
                         f"整理中 {sum(r['phase'] in ('prepare','clearing') for r in preparing)}",
                         f"等整空回执 {sum(r['phase']=='empty' for r in preparing)}",
                         f"累计已形成 {totals.get('prepared',0)}"))
        if totals.get("trial") or reasons.get("trial_worker") or reasons.get("bridge_warming"):
            passed = totals.get("trial_ok",0)
            legacy = sum(bool(r.get("aux")) for r in active.values())
            gain = f" 收益预约 {totals.get('trial_worthwhile',0)}" if "prepare" in resize else ""
            rows.append(("隔离试跑", f"在途 {trials}" + (f" 兼容 {legacy}" if legacy else ""),
                         f"执行通过 {passed}{gain} 跨型推进 {totals.get('cross_progress',0)}",
                         f"未通过或中断 {totals.get('trial',0)-trials-passed}",
                         f"等可试实例 {reasons.get('trial_worker',0)} 等心跳 {reasons.get('bridge_warming',0)}"))
    table(rows)
    if policy and resize:
        panels = focus.get("board", {}) if fresh else {}
        ready = [f"{k}@{panels[k]['through']:g}" for k in ("baseline","mechanism","mix-first","mix","batch")
                 if panels.get(k,{}).get("through")]
        if ready:
            items("可核验Mi ", ready)
    try:
        storage = read(state/"authority/storage.json")
        if storage:
            lag = round(now-storage["at"])
            brief = storage["brief"] + (f"  读数较旧 {lag}s" if lag > 180 or lag < -5 else "")
            items("磁盘估算 ", brief.removeprefix("磁盘估算 ").split("  "))
    except (OSError, KeyError, TypeError, ValueError):
        print("磁盘估算暂不可读")
    sys.stdout.flush()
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


def audit(state, attempts, minutes, now=None):
    """Pair both generations across the window, with a cutoff for ledger events."""
    now = time.time() if now is None else now
    since = now - minutes*60
    directory = state / "transitions"

    def event(name):
        token, revision = name.split(".")
        try:
            row = read(directory/name)
            if (not row or digest(row["task"]) != token or row["revision"] != int(revision)
                    or type(row["generation"]) is not int or type(row["at"]) not in (int, float)):
                return token, None
            return token, {k: row.get(k) for k in ("task", "state", "generation", "at", "revision",
                                                       "owner", "reason", "victims", "inspection")}
        except (OSError, KeyError, TypeError, ValueError, AttributeError):
            return token, None

    try:
        names = [p.name for p in directory.iterdir() if re.fullmatch(r"[a-f0-9]{64}\.[1-9][0-9]*", p.name)]
    except FileNotFoundError:
        names = []
    if not names:
        report = read(state / "coordinator-brief.json", {})
        counts = report.get("counts", {})
        if counts and counts.get("pending", 0) == report.get("total") and not any(
                v for k, v in counts.items() if k != "pending"):
            print("交接 尚无开工或让位记录")
            return Counter()
        print("交接 核对不到账本，请查路径和权限")
        return
    by_task, bad = {}, set()
    with ThreadPoolExecutor(6) as pool:
        for token, row in pool.map(event, names):
            if row is None:
                bad.add(token)
            elif row["at"] <= now:
                by_task.setdefault(row["task"], []).append(row)
    for k in list(by_task):
        events = by_task[k]
        events.sort(key=lambda r:r["revision"])
        if any(row["revision"] != i or i > 1 and row["at"] < events[i-2]["at"]
               for i, row in enumerate(events, 1)):
            bad.add(digest(k))
        if digest(k) in bad:
            del by_task[k]

    requests = {}
    for task, history in by_task.items():
        for i, row in enumerate(history):
            if row["state"] != "handover":
                continue
            gen = row["generation"]
            rest = [r for r in history[i+1:] if r["generation"] == gen]
            grant = next((r for r in rest if r["state"] == "running"), None)
            end = next((r for r in rest if r["state"] not in ("handover", "claimed", "running")), None)
            # Include unresolved older requests and any closing in this window.
            if end and end["at"] < since:
                continue
            requests.setdefault((task, gen), (row, rest, grant, end))

    def classify(item):
        row, rest, grant, end = item
        name, gen = row["task"], row["generation"]
        tag = short(name) + " g" + str(gen)
        evidence, exits, missing = 0, [], False
        for victim, g in (row["victims"] or {}).items():
            head = by_task.get(victim, [])
            if not any(r["generation"] == g and r["state"] == "running"
                       and r["at"] <= row["at"] and r["owner"] == row["owner"] for r in head):
                missing = True
                continue
            after = next((r for r in head if r["generation"] == g and r["at"] >= row["at"]
                          and r["state"] not in ("handover", "claimed", "running")), None)
            if after:
                exits.append(after["at"])
            if after and after["reason"] in ("priority_yield", "cooperative_yield"):
                ack = read(attempts/digest(victim)/str(g)/"yield-ack.json", {}).get("request", {})
                matched = (ack.get("task"), ack.get("generation"), ack.get("owner"),
                           ack.get("borrower_generation")) == (name, gen, row["owner"], g)
                if not matched:
                    missing = True
                else:
                    evidence += 1
        if not row["victims"] or missing:
            return "unknown", tag
        elapsed = round(now-row["at"])
        if grant:
            if end and end["state"] == "accepted":
                return "accepted", tag
            if end:
                return "interrupted", tag + " 获准后结束 " + str(end["reason"] or end["state"])
            step = read(attempts/digest(name)/str(gen)/"progress-r0.json", {}).get("step")
            if type(step) is int and step > 0:
                if grant["at"] < since:
                    return "older", tag
                return "step", tag
            age = round(now-grant["at"])
            return ("no_step" if age >= 600 and not name.startswith("confirmation-") else "starting",
                    f"{tag} 获准{age}s 尚无步号")
        if end:
            if end["state"] in ("withdrawn", "deferred"):
                return "control", tag
            if end["reason"] == "lost_participant":
                return "lost", tag + " 开工前会话失联"
            why = end["reason"] or end["state"]
            later = any(r["generation"] > gen and r["state"] == "running"
                        and not r["inspection"] for r in by_task[name])
            label = "后代已获准" if later else "后代未见许可"
            return ("miss" if evidence else "other", f"{tag} {why} {label}")
        if len(exits) < len(row["victims"]):
            return ("partial" if evidence else "saving", f"{tag} 已等{elapsed}s 旧代未全退")
        age = round(now-max(exits))
        phase = "已派待许可" if any(r["state"] == "claimed" for r in rest) else "待派单"
        return ("late" if age >= 300 else "waiting", f"{tag} 旧代全退{age}s {phase}")

    def check(item):
        try:
            return classify(item)
        except (OSError, TypeError, ValueError, KeyError, AttributeError):
            return "unknown", short(item[0]["task"])

    with ThreadPoolExecutor(6) as pool:
        results = [r for r in pool.map(check, requests.values()) if r[0] != "older"]
    c = Counter(x for x, _ in results)
    print(f"交接 近{minutes}分及未结{len(results)}笔  已让未接且已关闭{c['miss']}  全退待接{c['waiting']+c['late']}"
          f"（超5分{c['late']}） 原组未全退{c['saving']+c['partial']}  见步号或完成{c['accepted']+c['step']}")
    if c['no_step'] or c['interrupted'] or c['lost'] or c['other'] or c['unknown'] or bad or c['control'] or c['starting']:
        print(f"另计 获准待步号{c['starting']} 超10分未见步号{c['no_step']} 获准后中断{c['interrupted']}"
              f" 开工前失联{c['lost']} 人工停止{c['control']} 其他关闭{c['other']} 缺证{c['unknown']} 账本缺损{len(bad)}")
    order = ("miss", "late", "no_step", "partial", "other", "lost", "interrupted", "unknown", "saving")
    details = sorted((order.index(status), line) for status, line in results if status in order)
    for _, line in details[:3]:
        print("复核", line)
    return c


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=root_here(), help="含 job.py 的目录")
    parser.add_argument("--watch", type=int, default=0, help="间隔秒数，建议 60。只查活跃索引")
    parser.add_argument("--audit", nargs="?", const=60, type=int, metavar="分钟",
                        help="按双方代次查交接，默认最近 60 分钟及未结请求，会读取全批小账本")
    args = parser.parse_args()
    if args.audit is not None and args.audit < 1:
        parser.error("--audit 需要正整数分钟")
    if args.watch < 0:
        parser.error("--watch 需要非负整数")
    root = args.root.expanduser().resolve()
    loc = read(root / "locations.json", {})
    state = root / loc.get("state", "state")
    attempts = root / loc.get("attempts", state/"attempts")
    pulse = summary(state)
    if args.watch:
        watch(state, attempts, pulse, args.watch)
    if args.audit:
        print("正在配对交接记录，慢挂载机需要一些时间…", flush=True)
        audit(state, attempts, args.audit)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, TypeError, KeyError, AttributeError) as error:
        raise SystemExit(f"无法读取简报，请核对 --root 和挂载权限。{error}")
