"""One small coordinator view, also usable on the installation before the first worker."""

from collections import Counter, defaultdict
import time
import json


if __package__:
    from .r5_groups import names_for, with_sampling, group_detail
    from .task_codes import short_code
else:
    from r5_groups import names_for, with_sampling, group_detail
    from task_codes import short_code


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
    translations = {
        "pending": "等待",
        "running": "运行",
        "accepted": "通过",
        "blocked": "阻塞",
        "claimed": "已领",
        "deferred": "暂缓",
        "withdrawn": "撤项",
        "opening": "等卡",
        "handover": "交接",
    }
    done = [r for r in s["rows"] if r["probe"] == r["restore"] == "accepted"]
    if done:
        example = done[0]
        print(
            f"通过示例 {example['group']} {example['model']}  探针 {example['probe_id']}  恢复 {example['restore_id']}"
        )
    waiting = sorted(
        (r for r in s["rows"] if not r["probe"] == r["restore"] == "accepted"),
        key=lambda r: "blocked" not in (r["probe"], r["restore"]),
    )
    for row in waiting[:16]:
        p, r = row["probe"], row["restore"]
        key = row["restore_id"] if p == "accepted" else row["probe_id"]
        print(
            f"{row['group']} {row['model']}  探针 {translations.get(p, p)}  恢复 {translations.get(r, r)}  {key}"
        )
    if len(waiting) > 16:
        print(f"另有 {len(waiting) - 16} 对未通过，用 probes --json 查看全部")


def display(root, state, group, as_json):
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
        worksets = with_sampling({}, (t["metadata"]["r4"]["case"] for t in frozen["tasks"]))
        summary = summarize({t["id"]: t for t in frozen["tasks"]}, {}, {}, worksets)
        saved = {}
    prefix = (group or "") + "/"
    if group and group + "/*" not in summary:
        raise ValueError("未知组 " + group)
    if "mix" in worksets:
        questions = dict(questions, mix="同批量采样对照，顺序、交错 1 窗、交错 4 窗")
    view = {k: v for k, v in sorted(summary.items()) if (k.startswith(prefix) if group else "*" in k)}
    if as_json:
        print(
            json.dumps(
                dict(
                    at=saved.get("at"),
                    revision=saved.get("revision"),
                    counts=view,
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
            print(
                f"全站显存失败 {cap['events']} 次/{cap['tasks']} 项  其中已接受 {cap['accepted']} 项"
                f"  容量用尽阻塞 {cap['exhausted']} 项"
            )
    else:
        print("尚无协调器分组简报，显示初始冻结定义。")
    print("组/阶段  接受/登记  运行 已领 可派 阻塞 暂缓 撤项  已接受/已登记训练 Mi")
    for k, v in view.items():

        def n(*names):
            return sum(v.get(s, 0) for s in names)

        print(
            f"{k:18} {n('accepted')}/{n('total')}  {n('running')} {n('claimed', 'handover')} "
            f"{n('ready')} {n('blocked')} {n('deferred')} {n('withdrawn')} "
            f"{n('accepted_tokens') / 2**20:.2f}/{n('targets') / 2**20:.2f}  "
            + (questions.get(k.split("/")[0], "") if k.endswith("/*") else "")
        )
    if worksets:
        print("工作组可重叠，不重复计入全站。", *sorted(worksets))
    if group in worksets:
        print("工作组定义", json.dumps(worksets[group], ensure_ascii=False))
    elif group and group in design.get("groups", {}):
        print("预定长训", *design.get("fixed_groups", {}).get("panel-" + group, []))
        print("调参", *design.get("bins", {}).get(group, []))
    if "scientific_pending" in saved and group not in worksets:
        print(
            "待裁决",
            *[k for k in saved["scientific_pending"] if not group or k.endswith("-" + group)] or ["无"],
        )
    print("训练量按已接受段计，不含在途进度和未来扩项。可派只计依赖满足，实际还需匹配资源。")
