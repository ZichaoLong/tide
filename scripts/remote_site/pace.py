"""R4 挂载机只读诊断。窗口按开始扫描的时刻截断，步号按实际读取时间判定。"""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
import os
from task_codes import short_code
import re
from statistics import median
import time

NAME = re.compile(r"([0-9a-f]{64})\.([1-9][0-9]*)")
ACTIVE = ("claimed", "handover", "running")
SHORT = {"probe": "首测", "restore": "恢复", "tune4": "调4", "tune24": "调24",
         "exploration24": "探24", "batch12": "批12", "batch48": "批48", "bridge12": "桥12",
         "long96": "长96", "continue128": "续128", "formal96": "正96", "formal128": "正128",
         "confirmation": "确认"}


def load(path):
    try:
        with path.open("rb") as f:
            data = f.read(4 * 1024 * 1024 + 1)
        if len(data) <= 4 * 1024 * 1024:
            value = json.loads(data)
            if isinstance(value, dict):
                return value
    except (OSError, ValueError, RecursionError):
        pass
    return {}


def digest(name):
    return hashlib.sha256(name.encode()).hexdigest()


def number(x):
    return type(x) in (float, int) and 0 <= x < 1e20


def attempt(attempts, row):
    return attempts / digest(row["task"]) / str(row["generation"])


def ledger(state, pool, now):
    folder = state / "transitions"
    if not folder.exists() and (state / "view/batch.json").is_file():
        return [], 0, 0
    if not folder.exists():
        raise ValueError("还没有本站账本，请核对 --root 并确认协调器已在此目录注册")
    names = [name for name in os.listdir(folder) if NAME.fullmatch(name)]

    def event(name):
        key, rev = name.split(".")
        r = load(folder / name)
        if (not isinstance(r.get("task"), str) or digest(r["task"]) != key
                or str(r.get("revision")) != rev or type(r.get("revision")) is not int
                or type(r.get("generation")) is not int or r["generation"] < 0
                or not number(r.get("at")) or not isinstance(r.get("state"), str)):
            return key, None
        row = {k: r.get(k) for k in ("task", "state", "generation", "at", "revision", "owner",
                                     "reason", "checkpoint", "inspection", "victims")}
        row["priority"] = isinstance(r.get("decision"), dict) and r["decision"].get("recall") == "priority"
        try:
            row["cards"] = sum(len(p["slots"]) for p in r["parts"])
        except (KeyError, TypeError):
            row["cards"] = None
        return key, row

    rows, bad, future = defaultdict(list), set(), 0
    for key, row in pool.map(event, names):
        if row is None:
            bad.add(key)
        elif row["at"] <= now:
            rows[key].append(row)
        else:
            future += 1
    histories = []
    for key, events in rows.items():
        events.sort(key=lambda r: r["revision"])
        if any(r["revision"] != i or (i > 1 and r["at"] < events[i-2]["at"])
               for i, r in enumerate(events, 1)):
            bad.add(key)
        if key not in bad:
            histories.append(events)
    return histories, len(bad), future


def stages(group):
    c = Counter(r["task"].split("-", 1)[0] for r in group)
    return " ".join(f"{SHORT.get(k,k)}={v}" for k, v in c.most_common()) or "-"


def read_progress(attempts, row):
    p = attempt(attempts, row) / "progress-r0.json"
    try:
        with p.open("rb") as f:
            data = json.loads(f.read(65536))
        if (not isinstance(data, dict) or type(data.get("step")) is not int
                or data["step"] < 1 or not number(data.get("at"))):
            return "bad", None, None
        return "ok", data["step"], data["at"]
    except FileNotFoundError:
        return "absent", None, None
    except (OSError, ValueError, RecursionError):
        return "bad", None, None


def live_progress(live, attempts, pool, now):
    # 账本截止只用于确定任务代次。进度会在扫描期间更新，按逐项读取时刻算年龄。
    def reading(row):
        status, step, stamp = read_progress(attempts, row)
        if status != "ok":
            return status, None, False
        age = time.time() - stamp
        label = "ahead" if age < 0 else ("recent" if age <= 300 else "old")
        return label, step, now < stamp and age >= 0
    values = list(pool.map(reading, live))
    counts = Counter(k for k, _, _ in values)
    print(f"LIVE 账本运行{len(live)}项 {stages(live)} 5分内有步记录{counts['recent']} 更早{counts['old']} "
          f"无文件{counts['absent']} 读错{counts['bad']} 时间超前{counts['ahead']} "
          f"其中扫描期间更新{sum(int(x) for _,_,x in values)}", flush=True)
    return [s for _,s,_ in values]


def check_move(state, live, attempts, pool, before, since_scan, watch):
    # 直接比两次读到的步号，避免使用不同机器的时钟做进度判定。
    wait = since_scan + watch - time.monotonic()
    if wait > 0:
        print(f"等待约{math.ceil(wait)}秒再次读取同一代步号…", flush=True)
        time.sleep(wait)
    def compare(pair):
        row, first = pair
        mode, step, _ = read_progress(attempts, row)
        head = load(state / "view/tasks" / (digest(row["task"]) + ".json"))
        if head.get("task") != row["task"] or not number(head.get("revision")) or head["revision"] < row["revision"]:
            return "unknown"
        if head.get("generation") != row["generation"] or head.get("state") != "running":
            return "changed"
        if mode != "ok":
            return "unknown"
        if first is None:
            return "new"
        return "move" if step > first else ("same" if step == first else "unknown")
    c = Counter(pool.map(compare, zip(live, before)))
    print(f"MOVE 间隔≥{watch}秒 同代步号增长{c['move']} 不变{c['same']} 新见步号{c['new']} "
          f"已换代或离开运行{c['changed']} 无法判断{c['unknown']}")


def results(done, attempts, pool):
    def one(row):
        f = load(attempt(attempts, row) / "result-r0.json")
        try:
            if f["checkpoint"]["generation"] != row["generation"]:
                return {}
            return dict(chip=f["resources"]["chip_seconds"], steps=f["optimizer_steps"],
                        family=f["family"], parent=f["parent"], segment=f["segment_steps"])
        except (KeyError, TypeError):
            return {}
    return {r["task"]: v for r, v in zip(done, pool.map(one, done)) if v}


def incremental(v, data):
    try:
        sec, parent = v["chip"], v["parent"]
        if not number(sec) or not number(v["segment"]) or not number(v["steps"]):
            return None
        if parent["kind"] == "parent":
            prev = data[parent["task"]]
            if not number(prev["chip"]) or v["steps"] - v["segment"] != prev["steps"]:
                return None
            sec -= prev["chip"]
        elif parent["kind"] != "fresh" or v["steps"] != v["segment"]:
            return None
        return sec / 3600 if sec >= 0 else None
    except (KeyError, TypeError):
        return None


def cohort(tag, group, data):
    sample = [data[r["task"]] for r in group if r["task"] in data]
    costs = [incremental(v, data) for v in sample if v.get("segment") != 0]
    costs = [x for x in costs if x is not None]
    span = (group[-1]["at"] - group[0]["at"]) / 3600
    tide = sum(v["family"] == "tide" for v in sample)
    text = f"{median(costs):.3f}/{sum(costs)/len(costs):.3f}" if costs else "-"
    print(f"{tag} {len(group)}项 接受跨度{span:.2f}h {stages(group)} Tide={tide}/{len(sample)} "
          f"每项训练卡时中位/均值={text} 样本{len(costs)}")


def times(items):
    if not items:
        return "-"
    seq = sorted(items)
    return f"{median(seq):.0f}/{seq[math.ceil(.95 * len(seq)) - 1]:.0f}s"


def replay(state, attempts, row):
    """可见回退只看旧代 rank 0 的稀疏完整步记录。没有可靠起点时不补零。"""
    area = attempt(attempts, row)
    progress = load(area / "progress-r0.json")
    step = progress.get("step")
    if type(step) is not int or step < 0 or row.get("inspection"):
        return None, None
    cp = row["checkpoint"]
    if cp is None:
        try:
            task = load(state / "descriptors" / (digest(row["task"]) + ".json"))["task"]
            case = task["metadata"]["r4"]["case"]
            if task["id"] != row["task"] or case["start_tokens"] % case["update_tokens"]:
                return None, None
            base = case["start_tokens"] // case["update_tokens"]
        except (TypeError, KeyError, ZeroDivisionError):
            return None, None
    elif isinstance(cp, dict) and type(cp.get("step")) is int and cp["step"] >= 0:
        base = cp["step"]
    else:
        return None, None
    diff = max(0, step - base)
    path = f'attempts/{digest(row["task"])}/{row["generation"]}/checkpoints/{base}/complete.json'
    if not diff or not cp or cp.get("manifest") != path or not row["cards"]:
        return diff, None
    m = load(area / "metrics" / f"{base}-r0.json")
    if (m.get("last_step") != base or m.get("scope") != "global" or not number(m.get("steps")) or not m["steps"]
            or not number(m.get("seconds")) or not m["seconds"] or m.get("rank") != 0):
        return diff, None
    return diff, diff * row["cards"] * m["seconds"] / m["steps"] / 3600


def links(histories, since, state, attempts, pool, owners):
    # 按受让者的任务和代次追踪同一笔请求。旧代退出与物理卡重新可用之间还有延迟。
    bytask = {rows[0]["task"]: rows for rows in histories}
    endings, spans, attempts_by_task = Counter(), [], Counter()
    timeouts = []
    for name, rows in bytask.items():
        for i, row in enumerate(rows):
            if row["state"] != "handover" or row["at"] < since:
                continue
            g = row["generation"]
            if i and rows[i-1]["state"] == "handover" and rows[i-1]["generation"] == g:
                continue
            attempts_by_task[name] += 1
            rest = rows[i+1:]
            if any(r["state"] == "running" and r["generation"] == g for r in rest):
                endings["granted"] += 1
                continue
            end = next((r for r in rest if r["state"] not in ACTIVE or r["generation"] != g), None)
            if not end:
                endings["waiting"] += 1
            elif end["reason"] == "handover_timeout" and end["generation"] == g:
                timeouts.append((row, end))
                spans.append(end["at"] - row["at"])
            else:
                endings["other"] += 1
    if attempts_by_task:
        print(f"PAIR {sum(attempts_by_task.values())}次/{len(attempts_by_task)}项 最多单项{max(attempts_by_task.values())}次 "
              f"同代获准{endings['granted']} 超时{len(timeouts)} 其余退出{endings['other']} 在途{endings['waiting']}")
    if timeouts:
        def check(pair):
            row, end = pair
            victims = row.get("victims")
            if not isinstance(victims, dict) or not victims:
                return "unknown", False
            linked = unknown = pending = False
            for key, generation in victims.items():
                if type(generation) is not int or generation < 1:
                    unknown = True
                    continue
                old = bytask.get(key, [])
                at_end = next((e for e in reversed(old) if e["at"] <= end["at"]), None)
                ran = any(e["generation"] == generation and e["state"] == "running" and e["at"] <= row["at"] for e in old)
                if not at_end or not ran:
                    unknown = True
                elif at_end["generation"] == generation and at_end["state"] in ACTIVE:
                    pending = True
                ack = load(attempts / digest(key) / str(generation) / "yield-ack.json").get("request")
                if (isinstance(ack, dict) and ack.get("task") == row["task"]
                        and ack.get("generation") == row["generation"] and ack.get("owner") == row["owner"]
                        and ack.get("borrower_generation") == generation):
                    linked = True
            return ("pending" if pending else "unknown" if unknown else "clear"), linked
        matches = list(pool.map(check, timeouts))
        c = Counter(outcome for outcome, linked in matches)
        # 追踪同一个任务的最后一次超时，避免多个失败请求共用一个后来开工的回执。
        last = {row["task"]: row["generation"] for row, _ in timeouts}
        later = sum(any(r["generation"] > g and r["state"] == "running" and not r.get("inspection")
                        for r in bytask[name]) for name, g in last.items())
        print(f"TIMEOUT 账本旧代已全退{c['clear']} 未全退{c['pending']} 缺证{c['unknown']} "
              f"有匹配让位回执{sum(int(linked) for _,linked in matches)}/{len(timeouts)} "
              f"请求至超时中位/P95={times(spans)} 超时任务后来获准{later}/{len(last)}")
    if owners:
        def stop_reason(key):
            if not re.fullmatch(r"[a-zA-Z0-9_-]+", key):
                return "unknown"
            grant = load(state / "authority/grants" / (key + ".json"))
            if grant.get("session") != key or not grant.get("exit"):
                return "unknown"
            return grant.get("reason") if isinstance(grant.get("reason"), str) else "unknown"
        c = Counter(pool.map(stop_reason, owners))
        rest = len(owners) - sum(c[s] for s in ("lease_expired", "stopped", "missing_mailbox", "unknown"))
        print(f"EXIT 失联会话退出记录 心跳租期过期{c['lease_expired']} 自报停止{c['stopped']} "
              f"信箱缺失{c['missing_mailbox']} 其他{rest} 缺证{c['unknown']}")


def switches(histories, since, state, attempts, pool, now):
    counts, owners, hand, wait, lost = Counter(), set(), [], defaultdict(list), []
    for events in histories:
        # 时间按同一协调器账本的修订顺序。开工只指 running 许可。
        interrupted = False
        for i, r in enumerate(events):
            prev = events[i-1] if i else None
            s, why, g = r["state"], r["reason"], r["generation"]
            entered = (not prev or s != prev["state"] or g != prev["generation"])
            closed = prev and prev["state"] in ACTIVE and s not in ACTIVE and g == prev["generation"]
            if r["at"] >= since and s == "handover" and entered:
                counts["priority" if r["priority"] else "loan"] += 1
                if interrupted:
                    counts["after_lost"] += 1
                grant = next((e for e in events[i+1:] if e["state"] == "running" and e["generation"] == g), None)
                if grant:
                    hand.append(grant["at"] - r["at"])
            if not closed:
                continue
            interrupted = why == "lost_participant" and prev["state"] == "running"
            if r["at"] < since or r["inspection"]:
                continue
            if why == "handover_timeout":
                counts["timeout"] += 1
            if why == "lost_participant":
                if isinstance(r["owner"], str):
                    owners.add(r["owner"])
                if prev["state"] != "running":
                    counts["pre"] += 1
                    continue
                lost.append(r)
                kind = "LOST"
            elif why in ("cooperative_yield", "priority_yield"):
                kind = "YIELD"
            else:
                continue
            start = next((e for e in events[i+1:] if e["state"] == "running"
                          and e["generation"] > g and not e["inspection"]), None)
            wait[kind].append((r["task"], start["at"] - r["at"] if start else None, now - r["at"]))
    calls = counts["priority"] + counts["loan"]
    print(f"SWITCH 优先召回{counts['priority']} 借卡召回{counts['loan']} 其中上次运行失联{counts['after_lost']} "
          f"同代获准{len(hand)}/{calls} 请求到许可中位/P95={times(hand)} 窗口内超时{counts['timeout']}")
    links(histories, since, state, attempts, pool, owners)
    print(f"LOSS 失联会话{len(owners)} 许可前失联{counts['pre']} 许可后失联{len(lost)}代")
    for kind in ("LOST", "YIELD"):
        items = wait[kind]
        ok = [t for _, t, _ in items if t is not None]
        pending = [age for _, t, age in items if t is None]
        print(f"{kind} {len(items)}代/{len(set(k for k,_,_ in items))}项 再获许可{len(ok)} "
              f"中位/P95={times(ok)} 未再获许可{len(pending)} 最久{max(pending,default=0)/60:.1f}分")
    if lost:
        samples = list(pool.map(lambda row: replay(state, attempts, row), lost))
        visible = [steps for steps, _ in samples if steps is not None]
        estimates = [value for _, value in samples if value is not None]
        positive = sum(x > 0 for x in visible)
        text = f"REDO 有进度对照{len(visible)}/{len(lost)}"
        if visible:
            text += f" 可见回退{positive}代/{sum(visible)}步"
        if estimates:
            text += f" 其中可估{len(estimates)}/{positive}代 约{sum(estimates):.3f}训练卡时"
        else:
            text += " 无可计时的回退样本"
        print(text)
    print("LOST 许可后失联，YIELD 协作让位。等待从旧代关闭到新许可。REDO 只估部分回退，未计空卡、启动和读盘。")


def dispatch(status):
    data = status.get("dispatch") or {}
    if not data:
        print("DISPATCH 暂无调度摘要，请检查协调器版本与心跳")
        return
    recent = data.get("outcomes_15m", {})
    coverage = data.get("progress", {})
    print(f"DISPATCH r{status.get('revision')} seq={status.get('seq')} "
          f"{'收紧' if data.get('pressure') else '常规'} 交接{data.get('active')}/{data.get('cap')} "
          f"5分失联{data.get('lost_sessions_5m')} 15分获准/未成={recent.get('start',0)}/{recent.get('miss',0)} "
          f"修复旧信号{data.get('repaired')} 进度{coverage.get('sampled',0)}/{coverage.get('running',0)} "
          f"速度样本{coverage.get('paired',0)}")
    for active in data.get("transfers", [])[:3]:
        label = "待交接" if active["state"] == "handover" else "已派待许可"
        print(f"TAKE {short_code(active['task'])} g{active['generation']} {label} "
              f"原组{active['victims']} 累计等待{active['wait_s']}s")
    for item in data.get("keys", [])[:3]:
        task = item["task"]
        stage = task.split("-", 1)[0]
        basis = {"declared": "先验", "same_shape": "同形实测", "live": "同代步速"}.get(item["basis"], "缺测")
        print(f"KEY {short_code(task)} {SHORT.get(stage,stage)} 待派{item['wait_s']}s "
              f"候选组{item['unlock']} 排序链约{item['path_s']/3600:.1f}h {basis}")


def flow(histories, since, attempts, pool):
    by_task = {rows[0]["task"]: rows for rows in histories}
    requests = {}
    for events in histories:
        for i, row in enumerate(events):
            if row["state"] == "handover" and row["priority"] and row["at"] >= since:
                requests.setdefault((row["task"], row["generation"]), (row, events[i+1:]))

    def pair(item):
        row, later = item
        g = row["generation"]
        claim = next((r for r in later if r["state"] == "claimed" and r["generation"] == g), None)
        grant = next((r for r in later if r["state"] == "running" and r["generation"] == g), None)
        moved = claim and claim["owner"] != row["owner"]
        linked, cleared, ends = 0, 0, []
        for victim, gen in (row["victims"] or {}).items():
            if type(gen) is not int or gen <= 0:
                continue
            ack = load(attempts / digest(victim) / str(gen) / "yield-ack.json").get("request")
            if (isinstance(ack, dict) and ack.get("borrower_generation") == gen
                    and all(ack.get(k) == row[k] for k in ("task", "owner", "generation"))):
                linked += 1
            end = next((e for e in by_task.get(victim, ()) if e["generation"] == gen
                        and e["at"] >= row["at"] and e["state"] not in ACTIVE), None)
            if end:
                cleared += 1
                ends.append(end["at"])
        seen = False
        if grant:
            app = load(attempt(attempts, grant) / "application-r0.json")
            seen = app.get("task") == row["task"] and app.get("generation") == g and app.get("rank") == 0
        count = len(row["victims"] or {})
        delay = None
        if grant and not moved and ends and cleared == count and grant["at"] >= max(ends):
            delay = grant["at"] - max(ends)
        return (bool(count and linked == count), bool(count and cleared == count), bool(claim),
                bool(moved), bool(grant), seen, delay, claim["at"] - row["at"] if claim else None,
                grant["at"] - claim["at"] if claim and grant else None)

    values = list(pool.map(pair, requests.values()))
    ack, closed, claimed, moved, running, app = [sum(v[i] for v in values) for i in range(6)]
    delays, grants, starts = [[v[i] for v in values if v[i] is not None] for i in (6, 7, 8)]
    print(f"FLOW 优先{len(values)} 匹配全组保存{ack} 旧代全退{closed} 实际派单{claimed} 其中改派空组{moved} "
          f"同代获准{running} 见应用{app} 原地全退至许可中位/P95={times(delays)} 样本{len(delays)}")
    if requests:
        print(f"PHASE 请求至派单中位/P95={times(grants)} 派单至许可={times(starts)}")


def report(args, state, attempts):
    meta = load(state / "view/batch.json")
    now = time.time()
    since = now - args.hours * 3600
    dispatch(load(state / "authority/status.json"))
    print(f"只读扫描截至 {time.strftime('%m-%d %H:%M:%S', time.localtime(now))} 的可见账本，繁忙挂载机可能需要一些时间。", flush=True)
    with ThreadPoolExecutor(max_workers=args.readers) as pool:
        histories, bad, future = ledger(state, pool, now)
        heads = [rows[-1] for rows in histories]
        done = sorted((r for r in heads if r["state"] == "accepted"), key=lambda r: r["at"])
        live = [r for r in heads if r["state"] == "running"]
        recent = sum(r["at"] >= since for r in done)
        print(f"PACE 已接受{len(done)}/{meta.get('total','?')} 近{args.hours:g}h接受{recent} "
              f"账本缺损跳过{bad}项 截止后忽略{future}条", flush=True)
        n = min(len(done)//2, 200)
        if n and not args.brief:
            data = results(done, attempts, pool)
            cohort("FIRST", done[:n], data)
            cohort("LAST", done[-n:], data)
        before = live_progress(live, attempts, pool, now)
        sampled = time.monotonic()
        def training_rev(row):
            pin = load(attempt(attempts, row) / "site-program.json")
            rev = pin.get("revision")
            return str(rev) if type(rev) is int else "?"
        versions = Counter(pool.map(training_rev, live))
        if versions:
            print("PROGRAM 训练代次 " + " ".join(f"r{k}={v}" for k,v in sorted(versions.items())))
        flow(histories, since, attempts, pool)
        switches(histories, since, state, attempts, pool, now)
        if args.watch and live:
            check_move(state, live, attempts, pool, before, sampled, args.watch)
