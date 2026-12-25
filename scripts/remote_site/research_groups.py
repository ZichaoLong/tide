"""One small coordinator view, also usable on the installation before the first worker."""

from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import re
import time


if __package__:
    from .panel_table import capacity_cells, hardware_rows, items, table
    from .r5_groups import PURPOSE, RESERVED, names_for, with_sampling, group_detail
    from .task_codes import short_code
else:
    from panel_table import capacity_cells, hardware_rows, items, table
    from r5_groups import PURPOSE, RESERVED, names_for, with_sampling, group_detail
    from task_codes import short_code


LABELS = {
    "pending": "等待", "running": "运行", "accepted": "通过", "blocked": "阻塞",
    "claimed": "已领", "deferred": "暂缓", "withdrawn": "撤项", "opening": "等卡",
    "handover": "交接",
}


def display_oom(state, as_json):
    """Use error directories as hints, never count individual rank logs as OOMs."""
    def read(path):
        return json.loads(path.read_bytes())

    def lookup(token):
        try:
            index = read(state / "view/tasks" / (token + ".json"))
            task, revision = index["task"], index["revision"]
            if hashlib.sha256(task.encode()).hexdigest() != token or not isinstance(revision, int):
                return None
            row = read(state / "transitions" / f"{token}.{revision}")
            if any(row[k] != index[k] for k in ("task", "revision", "generation", "state")):
                return None
            events = row.get("capacity_failures")
            if not events:
                return {}
            last = events[-1]
            return dict(code=short_code(task), events=len(events), last_generation=last["generation"],
                        last_variant=last["variant"], kind=last["kind"], state=row["state"],
                        floor=row.get("capacity_floor"), budget_start=row.get("capacity_budget_start", 0),
                        generation=row["generation"], variant=row.get("variant"))
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            return None

    try:
        cap = read(state / "site-brief.json").get("capacity")
    except FileNotFoundError:
        cap = None
    try:
        tokens = [p.name for p in (state / "errors").iterdir() if re.fullmatch("[0-9a-f]{64}", p.name)]
    except FileNotFoundError:
        tokens = []
    with ThreadPoolExecutor(max_workers=4) as readers:
        results = list(readers.map(lookup, tokens))
    missing = results.count(None)
    rows = sorted((r for r in results if r),
                  key=lambda r: (r["state"] != "blocked", r["state"] == "accepted", -r["events"], r["code"]))
    totals = (len(rows), sum(r["events"] for r in rows), sum(r["state"] == "accepted" for r in rows))
    matched = cap is not None and totals == (cap["tasks"], cap["events"], cap["accepted"])
    if as_json:
        print(json.dumps(dict(capacity=cap, rows=rows, unreadable=missing, counts_match=matched)))
        return
    if cap:
        table([capacity_cells(cap)])
    if rows:
        kinds = {"oom": "未见争用", "contended_oom": "有争用", "unobserved_oom": "采样不足"}
        lines = [("任务短码", "次数", "上次OOM", "当时方案", "同卡情况", "代次", "现状", "当前方案", "重派下限")]
        for r in rows:
            active = r["state"] in ("running", "claimed", "handover")
            lines.append((r["code"], r["events"], f"g{r['last_generation']}", r["last_variant"],
                          kinds.get(r["kind"], "?"), f"g{r['generation']}",
                          "已接受" if r["state"] == "accepted" else LABELS.get(r["state"], r["state"]),
                          r["variant"] if active and r["variant"] else "-", f"t{r['floor']}" if r["floor"] else "-"))
        table(lines, right=(1, 2, 5))
        print("方案首段 n 是卡数，m 是每卡微批上限，末段 t 是显存回退档位。")
        print("按代次累计，含重派前历史。task 短码 --detail 查历代，task 短码 --generation 数字 查现场")
    elif matched and not missing:
        print("当前账本没有保留 OOM 记录。")
    elif cap is None and not tokens:
        print("等待协调器首次采样。")
        return
    if missing or not matched:
        print(f"明细核对不完整，读到 {totals[0]} 项 {totals[1]} 次，未能核对 {missing} 个索引。"
              "简报和任务更新时间可能不同，也可能缺少错误目录。")


def state_of(k, states, controls):
    label = states.get(k, {}).get("state", "pending")
    mode = controls.get(k, {}).get("status", "active")
    return mode if mode != "active" and label != "accepted" else label


def ready(task, label, states):
    return label in ("pending", "opening") and all(
        states.get(p, {}).get("state") == "accepted" for p in task["after"]
    )


def summarize(tasks, states, controls, worksets=None):
    stats = defaultdict(Counter)
    for name in worksets or {}:
        stats[name + "/*"]
    for k, t in tasks.items():
        meta = t["metadata"].get("r4", {})
        group = meta.get("cohort") or meta.get("family", "default")
        stage = meta.get("stage", "default")
        case = meta.get("case", {})
        label = state_of(k, states, controls)
        keys = [group + "/*", group + "/" + stage, "*/" + stage]
        if worksets:
            member = dict(
                group=group, stage=stage, case=case, line=meta.get("line"), family=meta.get("family")
            )
            for name in names_for(k, member, worksets):
                keys.extend([name + "/*", name + "/" + group_detail(name, member)])
        for key in keys:
            c = stats[key]
            c[label] += 1
            c["total"] += 1
            if ready(t, label, states):
                c["ready"] += 1
            length = case.get("target_tokens", 0) - case.get("start_tokens", 0)
            if label != "withdrawn":
                c["targets"] += length
            if label == "accepted":
                c["accepted_tokens"] += length
    return dict(stats)


def probe_summary(tasks, states, controls):
    rows = []
    waiting = Counter()
    opened = set()
    for k, t in tasks.items():
        meta = t["metadata"].get("r4", {})
        stage = meta.get("stage")
        if stage not in ("probe", "restore"):
            status = state_of(k, states, controls)
            if ready(t, status, states):
                waiting["ready"] += 1
            if status in ("running", "claimed", "handover", "accepted") or ready(t, status, states):
                opened.add(meta.get("cohort", "-"))
            continue
        if stage != "restore":
            continue
        parent = meta["case"].get("parent_task")
        previous = tasks.get(parent, {}).get("metadata", {}).get("r4", {})
        if (
            previous.get("stage") != "probe"
            or previous.get("model_id") != meta.get("model_id")
            or parent not in t["after"]
        ):
            raise ValueError("恢复任务未引用同一模型的探针 " + k)
        p = state_of(parent, states, controls)
        r = state_of(k, states, controls)
        group = meta.get("cohort", "-")
        rows.append(
            dict(
                group=group,
                model=meta["model_id"],
                probe=p,
                restore=r,
                probe_id=short_code(parent),
                restore_id=short_code(k),
            )
        )
    return dict(
        rows=sorted(rows, key=lambda x: (x["group"], x["model"])),
        total=len(rows),
        probe=sum(x["probe"] == "accepted" for x in rows),
        restored=sum(x["probe"] == x["restore"] == "accepted" for x in rows),
        blocked=sum("blocked" in (x["probe"], x["restore"]) for x in rows),
        opened=sorted(opened),
        ready=waiting["ready"],
    )


def advice(summary, pulse, report, now):
    if not pulse or not report or not summary:
        return "等待协调器首报，检查 job.py service"
    ages = [now - pulse["at"], now - report["sampled_at"]]
    if min(ages) < -5 or max(ages) > 180:
        return "简报过旧或时钟不一致，检查 job.py service"
    if summary["blocked"] or report.get("counts", {}).get("blocked"):
        return "发现阻塞，先看 job.py errors"
    if not report.get("visible_chips"):
        return "未见近期卡，检查平台分配和 job.py startup"
    if not summary["restored"]:
        return "等待首条探针和恢复均已接受"
    if not summary["ready"]:
        return "已有恢复通过，暂无普通任务积压"
    return "已有恢复通过，可按积压分批扩容"


def display_probes(state, as_json):
    def read(name):
        try:
            return json.loads((state / name).read_bytes())
        except FileNotFoundError:
            return {}

    saved = read("site-brief.json")
    report = read("coordinator-brief.json")
    pulse = read("authority/status.json")
    s = saved.get("probes", {})
    action = advice(s, pulse, report, time.time())
    if as_json:
        print(
            json.dumps(
                dict(
                    **s,
                    advice=action,
                    at=saved.get("at"),
                    revision=saved.get("revision"),
                    heartbeat=pulse.get("at"),
                    seq=pulse.get("seq"),
                    recent_nodes=report.get("recent_nodes"),
                    visible_chips=report.get("visible_chips"),
                    site_blocked=report.get("counts", {}).get("blocked"),
                ),
                ensure_ascii=False,
            )
        )
        return
    print(action)
    if not s:
        return
    stamp = time.strftime("%m-%d %H:%M:%S", time.localtime(saved["at"]))
    print(
        f"探针 {s['probe']}/{s['total']}  恢复 {s['restored']}/{s['total']}  探针对阻塞 {s['blocked']}  "
        f"普通可派 {s['ready']}  已解锁 {','.join(s['opened']) or '无'}  清单 r{saved['revision']}  状态更新 {stamp}"
    )
    if report:
        print(
            f"近期实例 {report.get('recent_nodes', '?')}  可见卡 {report.get('visible_chips', '?')}  "
            f"全站阻塞 {report.get('counts', {}).get('blocked', 0)}"
        )
    done = [r for r in s["rows"] if r["probe"] == r["restore"] == "accepted"]
    added = [r for r in s["rows"] if r["group"] == "J"]
    if added:
        print(f"新增 J 组  探针 {sum(r['probe']=='accepted' for r in added)}/{len(added)}  "
              f"恢复 {sum(r['restore']=='accepted' for r in added)}/{len(added)}")
    if done:
        example = done[0]
        print(
            f"通过示例 {example['group']} {example['model']}  探针 {example['probe_id']}  恢复 {example['restore_id']}"
        )
    waiting = sorted(
        (r for r in s["rows"] if not r["probe"] == r["restore"] == "accepted"),
        key=lambda r: "blocked" not in (r["probe"], r["restore"]),
    )
    rows = []
    for row in waiting[:16]:
        p, r = row["probe"], row["restore"]
        key = row["restore_id"] if p == "accepted" else row["probe_id"]
        rows.append((row["group"], row["model"], LABELS.get(p, p), LABELS.get(r, r), key))
    if rows:
        table([("组", "模型", "探针", "恢复", "待查短码"), *rows])
    if len(waiting) > 16:
        print(f"另有 {len(waiting) - 16} 对未通过，用 probes --json 查看全部")


def display(root, state, group, as_json):
    if group == "long":
        return show_long(state, as_json)
    def read(path):
        return json.loads(path.read_bytes())

    design = read(root / "base/inputs/research.json")["design"]
    questions = design.get("questions", {})
    path = state / "site-brief.json"
    saved = read(path) if path.exists() else {}
    worksets = saved.get("worksets", {})
    summary = saved.get("research")
    if not summary:
        frozen = read(root / "base/workload.json")
        if __package__:
            from .r5_groups import panel_models
        else:
            from r5_groups import panel_models
        worksets = with_sampling({}, (t["metadata"]["r4"]["case"] for t in frozen["tasks"]), panel_models(design))
        summary = summarize({t["id"]: t for t in frozen["tasks"]}, {}, {}, worksets)
        saved = {}
    prefix = (group or "") + "/"
    if group and group + "/*" not in summary:
        raise ValueError("未知组 " + group)
    questions = dict(questions, **PURPOSE)
    focus = state / "authority/research-progress.json"
    live = read(focus) if focus.exists() else {}
    board = live.get("board", {}) if live.get("revision") == saved.get("revision") else {}
    panels = {k:v for k,v in board.items() if group is None or group==k}
    view = {k: v for k, v in sorted(summary.items()) if (k.startswith(prefix) if group else "*" in k)}
    if as_json:
        print(
            json.dumps(
                dict(
                    at=saved.get("at"),
                    revision=saved.get("revision"),
                    counts=view, milestones=panels, detail=live.get("detail",{}).get(group,{}),
                    worksets=worksets,
                    questions=questions,
                    decisions_pending=saved.get("scientific_pending"),
                    capacity=saved.get("capacity"),
                ),
                ensure_ascii=False,
            )
        )
        return
    if saved:
        print(
            f"清单 r{saved['revision']}  状态变动时采样 {time.strftime('%F %T', time.localtime(saved['at']))}  服务存活另看 now"
        )
        cap = saved.get("capacity")
        if cap:
            table([capacity_cells(cap)])
            if cap["events"]:
                print("OOM 按失败代次计，同一项可多次，验收后仍保留。用 oom 看涉及任务的现状。")
    else:
        print("尚无协调器分组简报，显示初始冻结定义。")
    if panels:
        print("\n里程碑按保存点估计，导出时复核。A–H、J 在此只看 24 Mi 探索。")
        rows = [("组名", "接受/登记", "可核验Mi", "下档Mi", "尚缺", "用途")]
        for name, info in sorted(panels.items(), key=lambda x: (x[0] not in RESERVED, x[0])):
            level = info["through"]
            rows.append((name, f"{info['accepted']}/{info['total']}", f"{level:g}" if level else "部分",
                         info.get("next", "-"), info.get("missing", "-"), questions.get(name, "")))
        table(rows, right=(1, 2, 3, 4))
        if group:
            detail = live.get("detail", {}).get(group, {})
            if detail:
                order = {"sequential": 0, "mix1": 1, "mix4": 2}
                arms = sorted({arm for entries in detail.values() for arm in entries},
                              key=lambda a: (order.get(a, 3), a))
                print("\n各配置进度（Mi）")
                table([("模型与种子", *arms), *[
                    (model, *(entries.get(a, "-") for a in arms)) for model, entries in sorted(detail.items())
                ]], right=range(1, len(arms) + 1))
            level = panels[group]["through"]
            flag = f" --at-mi {int(level)}" if level >= 1 and level == int(level) else ""
            print(f"python3 job.py export --group {group} --only{flag} --output {group}.json.gz")
        else:
            print("查看配对用 group 组名。全站导出用 python3 job.py export --output r5-result.json.gz")

    print()
    rows = [("组/阶段", "接受/登记", "运行", "已领", "可派", "阻塞", "暂缓", "撤项", "训练Mi 接受/登记")]
    for k, item in view.items():
        v = Counter(item)
        rows.append((
            k, f"{v['accepted']}/{v['total']}", v["running"], v["claimed"] + v["handover"],
            v["ready"], v["blocked"], v["deferred"], v["withdrawn"],
            f"{v['accepted_tokens'] / 2**20:.2f}/{v['targets'] / 2**20:.2f}",
        ))
    table(rows, right=range(1, len(rows[0])))
    # When the live milestone sample is absent, keep the purpose of each group visible.
    missing = [(k[:-2], questions[k[:-2]]) for k in view
               if k.endswith("/*") and k[:-2] in questions and k[:-2] not in panels]
    if missing:
        table([("组名", "用途"), *missing])
    if worksets:
        items("工作组可重叠，不重复计入全站。", sorted(worksets))
    if group in worksets and group in ("recipe", "receive", "route", "follow"):
        print("按预登记任务分组，完整定义用 --json 查看。")
    elif group in worksets and group not in RESERVED:
        print("工作组定义", json.dumps(worksets[group], ensure_ascii=False))
    elif group and group in design.get("groups", {}):
        tuning = design.get("bins", {}).get(group, [])
        panel = design.get("fixed_groups", {}).get("panel-" + group, [])
        if tuning or panel:
            table([("模型", "预定长训", "调参"), *[
                (name, "是" if name in panel else "-", "是" if name in tuning else "-")
                for name in dict.fromkeys(panel + tuning)
            ]])
    if "scientific_pending" in saved and group not in worksets:
        pending = [k for k in saved["scientific_pending"] if not group or k.endswith("-" + group)]
        items("待裁决", pending or ["无"])
    print("训练量按已接受段计，不含在途进度和未来扩项。可派只计依赖满足，实际还需匹配资源。")


RESIZE_REASONS = {
    "waiting":"等自然空组，保留上限", "empty":"等整组空闲回执", "no_group":"等完整空组",
    "prepare_guard":"暂不为试跑移动任务", "unmeasured":"待试跑", "worthwhile":"收益通过", "confirmation":"待限次复测",
    "prepare":"等各接收实例确认", "clearing":"等普通任务接续", "release":"等原卡释放",
    "no_receiver":"无等宽接收位置", "compact_gain":"整理后净收益不足",
    "waiting_for_wider_group":"有限等待更宽实例", "adequate":"卡数已合适", "pressure":"高波动或开工积压",
    "reserve":"目标待确认", "yield":"等源代交还", "claimed":"已领，等推进", "review":"旧版未记录判断",
    "not_observed":"无近期原因", "capacity_trial_in_progress":"同档首测并发已满",
    "chip_width_hbm_or_occupancy":"宽度、显存或占用受限", "blocked":"阻塞", "deferred":"暂缓",
    "pending":"待派或等依赖", "handover":"优先交接", "opening":"等卡", "no_review":"等本代评估",
    "cooldown":"迁移冷却", "window":"近3小时已成功两次", "backoff":"连续失败退避",
    "unstable":"本代稳定期", "move_limit":"已达显式迁移上限", "disabled":"扩卡已暂停",
    "concurrency":"迁移与召回并发已满", "small_fleet":"小规模先派待领项",
    "protected":"交接或受保护", "source_missing":"等源实例心跳", "missing_progress":"等本代步号",
    "near_end":"即将完成", "priority":"先派高优先级", "no_vacancy":"无其他可预约实例",
    "next_turn":"待下一轮复评", "shortlist":"本轮未进候选，轮转复评", "budget":"本轮计算预算已用完",
    "scarce":"算力紧张，暂缓探索扩卡", "matched":"有匹配空位，待派发", "unknown":"证据不足",
    "independent_group":"等独立试跑空组", "forced":"强制扩卡", "safety":"仅核实安全", "directed_trial":"指定试跑", "explore":"充裕时探索测速",
    "source_rate":"等源代有效步速", "slow_trial":"同方案近期试跑偏慢，暂缓复测", "no_width":"空组卡数不足", "target_labels":"接收版本不符",
    "checkpoint_incompatible":"无兼容恢复方案", "cross_source":"缺源速度或标签",
    "cross_capacity":"跨型缺目标显存验收", "cross_speed":"缺同方案测速",
    "bridge_warming":"等旧实例新心跳", "trial_shape":"缺本方案试跑登记", "joint_next":"联合评估先派其他项",
    "slot_gap":"待复核原卡位",
    "trial_revoke":"试跑撤销待确认", "trial_ready":"等试跑各卡就绪", "no_trial_worker":"等兼容试跑实例",
    "adaptive_worker":"等030及以上扩展试跑实例",
    "trial_worker":"等025试跑实例", "trial":"试跑待接", "trial_running":"试跑中，源代继续",
    "trial_queue":"等试跑名额", "trial_backoff":"试跑退避",
    "gain":"预计提速不足", "saving":"预计净节省不足", "capacity_exhausted":"目标显存档已用尽",
    "host_threads_or_ram":"主机线程或内存不足", "observed_oom_at_this_occupancy":"目标有显存失败记录",
    "hardware_or_runtime_labels":"硬件或运行环境不符", "communication_domain_or_drain":"通信域不符或排空",
    "occupied":"目标有占用",
}


def arrangement(row):
    reason = row["reason"]
    text = RESIZE_REASONS.get(reason, reason)
    if row.get("route") == "bridge":
        text = "兼容" + text
    if row.get("mode") == "local":
        text = "原地扩卡 " + text
    elif row.get("mode") in ("compact","stage"):
        prefix = "试跑前整理" if row["mode"] == "stage" else "整理"
        text = f'{prefix} {row["cleared"]}/{row["helpers"]} ' + text
    elif row.get("mode") == "relocate":
        text = "等宽接续 " + text
        if row.get("leader"):
            text += " 为" + short_code(row["leader"])[2:6]
    if row.get("after"):
        chip = (row.get("target_chip") or "")
        text += (" 跨型" if row.get("cross") else " ") + f'→{chip + " " if chip else ""}{row["after"]}卡'
        if row.get("residents") and row.get("mode", "direct") == "direct":
            text += f'（原有{row["residents"]}项）'
    if row.get("wait_s"):
        text += f' 余{(row["wait_s"]+59)//60}分'
    if "higher" in row:
        text += f' {row["higher"]}'
    last = row.get("last_resize")
    if last and last.get("outcome")=="progress" and reason in ("cooldown","window","adequate"):
        how = {"local":"原地","compact":"整理","direct":"跨型" if last.get("cross") else "跨实例",
               "relocate":"等宽"}.get(last["mode"],"")
        text += f' 上次{how}{last["before"]}→{last["after"]}已推进'
    trial = row.get("last_trial")
    data = row.get("widths", [])
    sample = next((v for v in data if "raw" in v and v["reason"] in ("gain","saving")), None)
    if sample and not row.get("mode") and reason in ("gain","saving"):
        text = (f'{sample["chip"]}×{sample["width"]} 实测{sample["raw"]:.2f}倍 '
                f'折后{sample["adjusted"]:.2f}倍 {RESIZE_REASONS[sample["reason"]]}')
        more = next((v for v in data if v["width"] > sample["width"]), None)
        if more:
            text += f'，{more["width"]}卡' + RESIZE_REASONS.get(more["reason"], more["reason"])
    elif trial and row.get("mode") != "trial":
        why = trial["reason"]
        if why == "ok" and "ratio" not in trial:
            text += " 安全试跑通过"
        elif why == "ok":
            text += f' 试{trial["chip"]}×{trial["after"]} 折后{trial["ratio"]:.2f}倍'
        else:
            causes = {"oom":"OOM", "memory":"显存余量不足", "numeric":"数值", "operator":"算子",
                      "restore":"恢复或执行失败", "lost":"失联", "timeout":"超时", "receipt":"回执不全",
                      "checkpoint":"无完整保存", "cancelled":"已取消", "stale":"已换代",
                      "unavailable":"准入失败", "exit":"进程退出"}
            text += f' 上次试{trial["chip"]}×{trial["after"]} {causes.get(why,why)}'
    return text


def show_long(state, as_json, prefixes=(), *, show_all=False, limit=None, start=1,
              eight=False, running=False, detail=False):
    path = state / "authority/research-progress.json"
    if not path.exists():
        print("{}" if as_json else "等待协调器首次采样")
        return
    live = json.loads(path.read_bytes())
    relocations = live.get("relocations", {})
    if prefixes:
        if not all(re.fullmatch(r"(?:t-)?[0-9a-f]{4,12}", p.lower()) for p in prefixes):
            raise ValueError("long 使用短码或至少四位短码前缀，可指定多个")
        known = {k:short_code(k).removeprefix("t-") for k in (*live["long"], *relocations)}
        wanted = [p.lower().removeprefix("t-") for p in prefixes]
        live["long"] = {k:r for k,r in live["long"].items() if known[k].startswith(tuple(wanted))}
        if relocations:
            live["relocations"] = relocations = {k:r for k,r in relocations.items() if known[k].startswith(tuple(wanted))}
        live["unmatched"] = [p for p in wanted if not any(v.startswith(p) for v in known.values())]
    def selected(row):
        return (not running or row["state"] == "running") and (
            not eight or row["current"] < 8 and row["prefer"] == 8)

    if limit is not None and limit < 1 or start < 1 or show_all and limit is not None:
        raise ValueError("long 使用 --all 或 --limit 正整数，--start 从 1 开始")
    total = len(live["long"])
    rows = sorted(((k, r) for k, r in live["long"].items() if selected(r)),
                  key=lambda item: (-item[1]["remaining_s"], item[0]))
    count = len(rows)
    if limit is None and not (show_all or prefixes or eight or running or as_json):
        limit = 20
    rows = rows[start-1:None if limit is None else start-1+limit]
    if eight or running:
        relocations = live["relocations"] = {k:r for k,r in relocations.items() if selected(r)}
    if as_json:
        live["long"] = dict(rows)
        print(json.dumps(live, ensure_ascii=False))
        return
    age = round(time.time()-live["at"])
    label = "匹配的长任务" if prefixes else "长任务"
    print(f"采样距今 {age}s，{label} {total} 项。"
          "同实例空卡数×实例数", *[f"{n}×{v}" for n,v in sorted(live["idle"].items()) if n!="0"] or ["无"])
    if count != total or start > 1 or count > len(rows) or eight or running:
        print(f"筛选后 {count} 项，本次显示 {len(rows)} 项", f"从第 {start} 项开始" if rows else "")
    if live.get("hardware"):
        table(list(hardware_rows(live["hardware"])))
    if live.get("unmatched"):
        print("本次长任务表未列出", *live["unmatched"], "。可用 task 加完整短码查状态。")
    if relocations:
        print(f"另列 {len(relocations)} 项等宽接续，不计入 long 工作组。")
    if age > 180 or age < -5:
        print("采样过旧或时钟不符，先核对 service")
    lines = [("短码", "代次", "现/荐卡", "剩余", "同型空组(2/4/8)", "当前卡型", "安排", "依据", "优先级", "阶段", "模型", "状态")]
    visible = [*rows, *relocations.items()]
    for k,r in visible:
        source = {"declared":"先验","same_shape":"同型","live":"实测"}.get(r["basis"], "?")
        if r["sample_at"]:
            source += f'({round(time.time()-r["sample_at"])}s前)'
        groups = r.get("groups")
        counts = "/".join(str(groups.get(n, "-")) for n in ("2","4","8")) if groups else "-"
        action = arrangement(r)
        if r.get("requested"):
            minutes = max(0, int((r["expires"] - time.time() + 59) // 60))
            action = ("强制" if r.get("force") else "先测") + f'指定{r["requested"]}卡余{minutes}分 ' + action
        elif r.get("trigger") == "operator":
            action = "指定扩卡 " + action
        elif r.get("trigger") == "surplus":
            action = "空组充裕提前复评 " + action
        lines.append((short_code(k), f'g{r["generation"]}', f'{r["current"]}/{r["prefer"]}',
                      f'{r["remaining_s"]/3600:.1f}h', counts,
                      r.get("chip") or "-", action, source, r["priority"], r["stage"], r["model"],
                      LABELS.get(r.get("state"), "-")))
    if rows or relocations:
        table(lines, right=(1, 2, 3, 4, 8))
        print("同型空组按至少 2/4/8 张空卡分别计其他同型同容量实例，可重叠。尚需核实准入。"
              "在途项显示预约时读数。短横线表示不适用或缺读数。")
    if detail and visible:
        print("最近一轮被拒次数，按方案或实例计。缺记录时不能推断具体原因。")
        for k,r in visible:
            print(short_code(k), " ".join(f"{RESIZE_REASONS.get(why, why)}×{n}"
                  for why,n in r.get("rejections", {}).items()) or "未记录")
    if start - 1 + len(rows) < count:
        print("用 long --all 看全部，long --start", start + len(rows), "继续。可加 --eight --running 筛选。")
