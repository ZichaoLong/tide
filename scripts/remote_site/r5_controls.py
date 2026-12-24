"""Small, read-only views and named operator requests for mounted R5 batches."""

from collections import defaultdict
import hashlib
import re
import time

if __package__:
    from .install import load
    from .panel_table import table
    from .research_groups import LABELS
    from .task_codes import short_code
else:
    from install import load
    from panel_table import table
    from research_groups import LABELS
    from task_codes import short_code


def prefixes(args):
    values = tuple(s.lower().removeprefix("t-") for s in args)
    if not all(re.fullmatch("[0-9a-f]{4,12}", s) for s in values):
        raise ValueError("请用完整短码或 4 至 12 位十六进制前缀")
    return values


def resolve(keys, args):
    known = {k: short_code(k).removeprefix("t-") for k in keys}
    result = []
    for arg in prefixes(args):
        hits = [k for k, code in known.items() if code.startswith(arg)]
        if len(hits) != 1:
            raise ValueError(f"{arg} 未匹配或不唯一，请补足短码 " + " ".join(map(short_code, hits[:6])))
        result.extend(hits)
    if not result or len(set(result)) != len(result):
        raise ValueError("请给出一个或多个不同任务的短码")
    return result


def display_requests(requests, active):
    now = time.time()
    lines = [("人工请求", "代次", "意向", "有效期余", "协调器最近采样")]
    for k, v in requests.items():
        seconds = v["expires"] - now
        if seconds <= 0:
            status = "已过期"
        elif k not in active:
            status = "等复评或派发"
        elif active[k].get("request") == v["id"]:
            status = "在途，查 long"
        else:
            status = "另有在途安排"
        lines.append((short_code(k), f'g{v["generation"]}', f'扩至{v["width"]}卡' if v["width"] else "首测增额",
                      f'{max(0, int((seconds + 59)//60))}分', status))
    table(lines, right=(1,3))


def adjust(state, name, mode, args, minutes):
    from runqlib.work_adjust import head, submit
    from runqlib.work_ledger import Journal
    j = Journal(state)
    keys = resolve(j.config["tasks"], args)
    cancel = mode == "cancel"
    kind = "widen" if name == "resize" else "extra"
    width = int(mode) if kind == "widen" and not cancel else None
    expected = {}
    if not cancel:
        snap = load(state / "authority/research-progress.json")
        for k in keys:
            code = short_code(k)
            task, row = j.config["tasks"][k], head(j, k)
            expected[k] = row["generation"]
            if width:
                shown = snap.get("long", {}).get(k)
                if shown and shown["generation"] != row["generation"]:
                    raise ValueError(f"{code} 已换代，请等新采样后复查 long")
                if row["state"] != "running" or not task.get("scale", {}).get("migrate"):
                    raise ValueError(f"{code} 仅可指定已开工且允许扩卡的长任务")
                old = next(v for v in task["variants"] if v["id"] == row["variant"])
                if old["chips"] >= width or not any(v["chips"] == width for v in task["variants"]):
                    raise ValueError(f'{code} 当前 {old["chips"]} 卡，需指定已登记且更宽的方案')
            elif row["state"] != "pending" or not task.get("capacity"):
                raise ValueError(f"{code} 增额只用于待领任务，运行项请查 long 和 resize")
    try:
        result = submit(j, keys, "cancel" if cancel else kind, kind=kind, width=width,
                        expected=expected, seconds=minutes * 60)
    except ValueError as exc:
        raise ValueError(f"本批未写入，请复核任务、代次和协调器所在主机。{exc}") from exc
    for k, request in result["tasks"].items():
        if cancel:
            print(short_code(k), "已撤销此类请求或原无请求。已发交还和已认领任务继续，自动策略保留。")
        else:
            label = f"指定扩至 {width} 卡" if width else "申请首测增额"
            print(short_code(k), f'g{request["generation"]}', label,
                  "有效至", time.strftime("%m-%d %H:%M:%S", time.localtime(request["expires"])))
    if not cancel:
        print("已登记，待协调器复核。相同请求重放沿用原期限。用 resize 查看最近采样。")


def pilot_board(manager, now):
    """Report unproven, full capacity tiers without reading any attempt files."""
    from runqlib import capacity
    j, policy = manager.resize.j, manager.policy
    tasks, states = j.config["tasks"], j.cache
    stable = getattr(policy, "stable", {})
    index = capacity.Index(tasks, states, stable)
    details = getattr(getattr(policy.provider, "pilots", None), "details", {})
    holders, targets = defaultdict(list), defaultdict(list)
    for k in policy.ready:
        if k in tasks and tasks[k].get("capacity"):
            targets[tasks[k]["capacity"]["key"]].append(k)
    for k, row in states.items():
        if (row["state"] not in ("running", "claimed", "handover") or not row.get("parts")
                or not tasks.get(k, {}).get("capacity")):
            continue
        task = tasks[k]
        env = row["parts"][0]["labels"]
        v = next(v for v in task["variants"] if v["id"] == row["variant"])
        slot = (capacity.group(task, env), v["memory_level"])
        holders[slot].append((k, row, env))
    for k, rec in manager.resize.active.items():
        if rec["phase"] == "trial" and tasks[k].get("capacity"):
            slot = index.record(tasks[k], rec["variant"], rec["labels"])
            holders[slot].append((k, dict(state="trial", variant=rec["variant"],
                                          generation=rec["generation"], started_at=rec["created"]), rec["labels"]))
    result = []
    for slot, members in holders.items():
        k, _, labels = members[0]
        task = tasks[k]
        cap = task["capacity"]["concurrent"]
        if slot in index.proven or index.active[slot] < cap:
            continue
        occupants = []
        for key, row, _ in members:
            g = row["generation"]
            state = row["state"]
            sample = details.get((key, g), {}) if state == "running" else {}
            reason = sample.get("reason", "待采样") if state == "running" else (
                "隔离试跑" if state == "trial" else LABELS.get(state, state))
            if reason == "符合" and stable.get(key) != g:
                reason = "证据过期或调度受限"
            occupants.append(dict(task=key, generation=g, variant=row["variant"], state=state,
                                  runtime=round(now-row["started_at"]) if row.get("started_at") else None,
                                  peak_mib=sample.get("peak_mib"), evidence=reason))
        waiting = []
        for other in sorted(targets[slot[0][0]]):
            head = states.get(other, {})
            if index.level(tasks[other], head, labels)[0] == slot[1]:
                waiting.append(other)
        valid = sum(index.stable[slot].values())
        if slot in index.suspended:
            reason = "本档有显存失败记录"
        elif not getattr(manager, "advanced", False) or not getattr(manager, "resize_enabled", True):
            reason = "增额策略关闭"
        elif getattr(policy, "pressure", False):
            reason = "调度承压"
        elif len(members) >= cap + 2:
            reason = "已达临时上限"
        elif valid != len(members):
            reason = f"稳定证据 {valid}/{len(members)}"
        elif len(members) == cap and len(index.stable[slot]) == 1:
            reason = "同方案可自动加1"
        else:
            reason = "可申请已验证方案加1"
        result.append(dict(chip=labels.get("chip_model"), program=labels.get("program"),
                           capacity_mib=labels.get("chip_capacity_mib"), level=slot[1], cap=cap,
                           scope=hashlib.sha256(repr(slot).encode()).hexdigest()[:8],
                           occupants=occupants, waiting=waiting, reason=reason))
    return sorted(result, key=lambda group: (not group["waiting"], group["scope"]))


def display_pilots(state, args, as_json):
    import json
    snap = load(state / "authority/research-progress.json")
    filters = prefixes(args)
    rows = []
    for group in snap.get("pilots", []):
        keys = [*group["waiting"], *(h["task"] for h in group["occupants"])]
        if not filters or any(short_code(k).removeprefix("t-").startswith(filters) for k in keys):
            rows.append(group)
    if as_json:
        print(json.dumps(dict(at=snap.get("at"), pilots=rows), ensure_ascii=False))
        return
    if "pilots" not in snap:
        print("等待 029 协调器首次采样，请核对 service")
        return
    age = round(time.time()-snap["at"])
    print(f"采样距今 {age}s，匹配 {len(rows)} 个尚未验收且名额已满的环境档")
    if age > 180 or age < -5:
        print("采样过旧或时钟不符，先核对 service")
    for group in rows:
        print(f'{group["chip"]} {group["capacity_mib"]}MiB r{group["program"]} t{group["level"]}',
              group["scope"], f'占用 {len(group["occupants"])}/{group["cap"]}', group["reason"])
        lines = [("占用短码", "代次", "执行方案", "时长", "采样峰值", "证据")]
        for item in group["occupants"]:
            runtime, peak = item["runtime"], item.get("peak_mib")
            lines.append((short_code(item["task"]), f'g{item["generation"]}', item["variant"],
                          f"{runtime//60}分" if runtime is not None else "-",
                          f"{peak/1024:.2f}GiB" if peak else "-", item["evidence"]))
        table(lines, right=(1,3,4))
        print("同档待领", " ".join(map(short_code, group["waiting"])) or "无")
    if rows:
        print("待领按该环境的显存档列出，可能跨栏重复。进程峰值只作参考，缺测或争用时不增额。")
