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
        lines.append((short_code(k), f'g{v["generation"]}', ("强制" if v.get("force") else "先测") + f'扩至{v["width"]}卡' if v["width"] else "首测增额",
                      f'{max(0, int((seconds + 59)//60))}分', status))
    table(lines, right=(1,3))


def adjust(state, name, mode, args, minutes, force=False):
    if __package__:
        from .r4_dispatch import expandable
    else:
        from r4_dispatch import expandable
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
                if row["state"] != "running" or not (task.get("scale", {}).get("migrate") or expandable(task)):
                    raise ValueError(f"{code} 仅可指定已开工且允许扩卡的长任务")
                old = next(v for v in task["variants"] if v["id"] == row["variant"])
                if old["chips"] >= width or not any(v["chips"] == width for v in task["variants"]):
                    raise ValueError(f'{code} 当前 {old["chips"]} 卡，需指定已登记且更宽的方案')
            elif row["state"] != "pending" or not task.get("capacity"):
                raise ValueError(f"{code} 增额只用于待领任务，运行项请查 long 和 resize")
    try:
        result = submit(j, keys, "cancel" if cancel else kind, kind=kind, width=width,
                        expected=expected, seconds=minutes * 60, force=force, eligible=expandable)
    except ValueError as exc:
        raise ValueError(f"本批未写入，请复核任务、代次和协调器所在主机。{exc}") from exc
    for k, request in result["tasks"].items():
        if cancel:
            print(short_code(k), "已撤销此类请求或原无请求。已发交还和已认领任务继续，自动策略保留。")
        else:
            label = f"指定扩至 {width} 卡" if width else "申请首测增额"
            if width:
                label += "，强制，保留安全核验" if request.get("force") else "，先测收益"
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
    index = capacity.Index(tasks, states, stable, mature=getattr(policy, "mature", None))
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
            if reason in ("符合", "长期稳定", "短稳，等24步与两次保存") and stable.get(key) != g:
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
        elif index.mature.get(slot):
            plans = sorted({row["variant"] for key,row,_ in members
                            if getattr(policy, "mature", {}).get(key) == row["generation"]})
            reason = "长期稳定 " + ",".join(plans) + "，按同方案渐增"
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
        print("等待协调器首次采样，请核对 service")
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


def queue_board(manager, sets, eligible, now):
    """One bounded DAG snapshot. A reader never traverses attempt directories."""
    if __package__:
        from .r5_groups import names_for
        from .research_groups import state_of
    else:
        from r5_groups import names_for
        from research_groups import state_of
    p, j = manager.policy, manager.resize.j
    rows = {}
    for key, task in j.config["tasks"].items():
        meta = task["metadata"]["r4"]
        case = meta["case"]
        member = dict(group=meta["cohort"], case=case, stage=meta["stage"], family=meta["family"],
                      line=meta.get("line"))
        groups = names_for(key, member, sets)
        if member["group"] not in sets:
            groups.append(member["group"])
        stage = state_of(key, j.cache, j.control.controls)
        info = p.hints.get(key, {})
        row = dict(model=case["model_id"], stage=member["stage"], state=stage, priority=task.get("priority", 0),
                   groups=sorted(set(groups)), after=task.get("after", []))
        if key in eligible:
            row["reason"] = eligible[key]
            if key in getattr(p, "waiting", {}):
                row["wait_s"] = int(max(0, now-p.waiting[key]))
        if stage == "running" and info.get("generation") == j.cache[key]["generation"]:
            if info.get("fraction") is not None:
                row["progress"] = round(100 * info["fraction"], 2)
            if info.get("remaining_s") is not None:
                row["remaining_s"] = round(info["remaining_s"])
                row["basis"] = info.get("basis")
        rows[key] = row
    return rows


MODES = {"auto":"自动", "abundant":"充裕", "balanced":"均衡", "scarce":"紧张"}


def dispatch_view(state, a):
    import json
    from collections import Counter
    if __package__:
        from .research_groups import RESIZE_REASONS
    else:
        from research_groups import RESIZE_REASONS
    if a.action == "resources" and a.args:
        if len(a.args) != 1 or a.args[0] not in ("auto", "scarce", "abundant") or a.json:
            raise ValueError("使用 resources [auto|abundant|scarce]，仅临时策略可加 --minutes")
        from runqlib.work_adjust import resources
        from runqlib.work_ledger import Journal
        setting = resources(Journal(state), a.args[0], (a.minutes or 180)*60)
        until = "" if a.args == ["auto"] else time.strftime(" 至 %m-%d %H:%M",time.localtime(setting["expires"]))
        print("已登记", MODES[setting["mode"]] + until, "，等协调器复评。压力和安全保护保留。")
        return
    if a.action == "waiting" and a.args or a.action == "deps" and len(a.args) != 1:
        raise ValueError("使用 waiting [--group J] 或 deps 短码")
    snap = load(state / "authority/research-progress.json")
    rows = snap.get("queue", {})
    supply = snap.get("supply", {})
    age = round(time.time()-snap.get("at",0))
    if not a.json:
        if not rows:
            print("等待协调器首次采样，请核对 service")
            return
        print(f"采样距今 {age}s", "，采样过旧或时钟不符，先核对 service" if not -5 <= age <= 180 else "")

    def parents(k):
        return [v for v in rows[k]["after"] if rows.get(v, {}).get("state") != "accepted"]

    waiting = [k for k,r in rows.items() if r["state"] in ("pending","opening")]
    ready = [k for k in waiting if not parents(k)]
    if a.action == "resources":
        causes = Counter(rows[k].get("reason","unknown") for k in ready)
        moves = snap.get("moves", {})
        if a.json:
            print(json.dumps(dict(at=snap.get("at"), supply=supply, ready=len(ready),
                  dependencies=len(waiting)-len(ready), causes=causes, moves=moves, reasons=snap.get("reasons"),
                  hardware=snap.get("hardware", []))))
            return
        if not supply or not -5 <= time.time()-supply.get("at",0) <= 90:
            print("供需缺测或过旧，查 service 与 resize 的增强设置")
        else:
            until = time.strftime(" 至 %m-%d %H:%M", time.localtime(supply["expires"])) if supply.get("expires") else ""
            print("策略", MODES[supply["setting"]] + until, "近5分失联", supply["losses"],
                  "调度延迟", str(supply["delay"])+"s", "开工或召回承压" if supply["pressure"] else "")
            lines = [("卡型","生效","空/总","可预约","匹配待派","同机暂留","可扩余","余最大组","可预约分布")]
            for name,c in sorted(supply["classes"].items()):
                groups = " ".join(f"{n}×{c['groups'][n]}" for n in sorted(c["groups"],key=int))
                mode = MODES[c["mode"]] + ("保护" if c.get("guard") else "")
                est = [c["matched"], c.get("held",0), c["spare"], c["largest"]] if supply["complete"] else ["?"]*4
                lines.append((name,mode,f'{c["idle"]}/{c["total"]}',c["usable"],*est,groups or "-"))
            if len(lines)>1:
                table(lines, right=(2,3,4,5,6,7))
            else:
                print("尚无已确认的实例，空卡和匹配情况未知")
            print("按实例扣除占用和预约。估配待派时同机余卡暂留。可扩余仍须核验目标宽度、显存、恢复和收益。")
            if not supply["complete"]:
                print("估配未覆盖全部任务，不据此判断富余。")
        capable = [f'{h["chip"]} {h["adaptive_hosts"]}/{h["hosts"]} 台，最大空组 {h["adaptive_max"]}'
                   for h in snap.get("hardware", ()) if "adaptive_hosts" in h]
        if capable:
            print("扩展试跑（030 及以上）", "  ".join(capable))
        print("待派",len(ready),"项，等依赖",len(waiting)-len(ready),"项，最近等待原因",
              " ".join(f"{RESIZE_REASONS.get(k,k)}×{v}" for k,v in causes.most_common(6)) or "无")
        print("扩卡与整理在途",sum(moves.values())-moves.get("trial",0),"隔离试跑",moves.get("trial",0),
              "，评估", " ".join(f"{RESIZE_REASONS.get(k,k)}×{v}" for k,v in
                                   Counter(snap.get("reasons",{})).most_common(6)) or "无")
        return
    selection = []
    if a.action == "waiting":
        if a.group and not any(a.group in r["groups"] for r in rows.values()):
            raise ValueError("工作组不存在或未采样，请查 groups")
        for k in sorted(waiting, key=lambda k:(bool(parents(k)), -rows[k]["priority"], -rows[k].get("wait_s",0),k)):
            if not a.group or a.group in rows[k]["groups"]:
                selection.append((k, "等依赖" if parents(k) else "待派"))
    else:
        root = resolve(rows, a.args)[0]
        selection = [(root,"本项")]
        seen = {root}
        for key, relation in selection:
            for dep in rows[key]["after"] if key == root else parents(key):
                if dep not in seen and dep in rows:
                    selection.append((dep,"直接前置" if key==root else "上游"))
                    seen.add(dep)
        selection.extend((k,"直接后继") for k in rows if root in rows[k]["after"] and k not in seen)
    total = len(selection)
    if a.action == "waiting":
        n = sum(rel=="待派" for _,rel in selection)
        start = getattr(a, "start", None) or 1
        limit = getattr(a, "limit", None)
        if limit is None and not (a.json or getattr(a, "all", False)):
            limit = 20
        selection = selection[start-1:None if limit is None else start-1+limit]
        if not a.json:
            print(a.group or "全站", "待派", n, "等依赖", total-n, "优先级数值越大越靠前")
            if len(selection) < total:
                print(f"从第 {start} 项显示 {len(selection)}/{total}，用 --all 看全部，--start 和 --limit 分页")
    if a.json:
        print(json.dumps(dict(at=snap.get("at"), total=total, tasks={k:dict(rows[k], relation=rel, missing=parents(k))
                                                           for k,rel in selection}), ensure_ascii=False))
        return
    lines = [("关系","短码","优先","阶段","状态","进度/预计余","等待或未完前置","模型")]
    for k,relation in selection:
        r = rows[k]
        reason = r.get("reason")
        missing = parents(k)
        why = " ".join(short_code(x) for x in missing) or RESIZE_REASONS.get(reason, reason) or "-"
        if r.get("wait_s") is not None:
            why += f' {r["wait_s"]//60}分'
        progress = f'{r["progress"]:.1f}%' if "progress" in r else "-"
        if "remaining_s" in r:
            progress += f'/{"~" if r.get("basis")!="live" else ""}{r["remaining_s"]/3600:.1f}h'
        lines.append((relation,short_code(k),r["priority"],r["stage"],LABELS.get(r["state"],r["state"]),
                      progress,why,r["model"]))
    table(lines,right=(2,5))
    if a.action == "deps":
        print("显示已登记的依赖。~ 采用先验，缺测用 - 。条件任务须等科研裁决后才会出现。")
