"""One small coordinator view, also usable on the installation before the first worker."""

from collections import Counter, defaultdict
import time
import json


def summarize(tasks, states, controls):
    stats = defaultdict(Counter)
    for k, t in tasks.items():
        meta = t["metadata"].get("r4", {})
        group = meta.get("cohort") or meta.get("family", "default")
        stage = meta.get("stage", "default")
        label = states.get(k, {}).get("state", "pending")
        mode = controls.get(k, {}).get("status", "active")
        if mode != "active" and label != "accepted":
            label = mode
        for key in (group + "/*", group + "/" + stage, "*/" + stage):
            c = stats[key]
            c[label] += 1
            c["total"] += 1
            if label in ("pending", "opening") and all(
                states.get(p, {}).get("state") == "accepted" for p in t["after"]
            ):
                c["ready"] += 1
            case = meta.get("case", {})
            length = case.get("target_tokens", 0) - case.get("start_tokens", 0)
            if label != "withdrawn":
                c["targets"] += length
            if label == "accepted":
                c["accepted_tokens"] += length
    return dict(stats)


def display(root, state, group, as_json):
    def read(path):
        return json.loads(path.read_bytes())

    design = read(root / "base/inputs/research.json")["design"]
    questions = design.get("questions", {})
    path = state / "site-brief.json"
    saved = read(path) if path.exists() else {}
    summary = saved.get("research")
    if not summary:
        frozen = read(root / "base/workload.json")
        summary = summarize({t["id"]: t for t in frozen["tasks"]}, {}, {})
        saved = {}
    prefix = (group or "") + "/"
    if group and group + "/*" not in summary:
        raise ValueError("未知组 " + group)
    view = {k: v for k, v in sorted(summary.items()) if (k.startswith(prefix) if group else "*" in k)}
    if as_json:
        print(
            json.dumps(
                dict(
                    at=saved.get("at"),
                    revision=saved.get("revision"),
                    counts=view,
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
            print(f"全站显存失败 {cap['events']} 次/{cap['tasks']} 项  其中已接受 {cap['accepted']} 项"
                  f"  容量用尽阻塞 {cap['exhausted']} 项")
    else:
        print("尚无协调器分组简报，显示初始冻结定义。")
    print("组/阶段  接受/登记  运行 已领 可派 阻塞 暂缓 撤项  已接受/已登记训练 Mi")
    for k, v in view.items():

        def n(*names):
            return sum(v.get(s, 0) for s in names)

        print(
            f"{k:18} {n('accepted')}/{v['total']}  {n('running')} {n('claimed', 'handover')} "
            f"{n('ready')} {n('blocked')} {n('deferred')} {n('withdrawn')} "
            f"{n('accepted_tokens') / 2**20:.2f}/{n('targets') / 2**20:.2f}  "
            + (questions.get(k.split("/")[0], "") if k.endswith("/*") else "")
        )
    if group:
        print("预定长训", *design.get("fixed_groups", {}).get("panel-" + group, []))
        print("调参", *design.get("bins", {}).get(group, []))
    if "scientific_pending" in saved:
        print(
            "待裁决",
            *[k for k in saved["scientific_pending"] if not group or k.endswith("-" + group)] or ["无"],
        )
    print("训练量按已接受段计，不含在途进度和未来扩项。可派只计依赖满足，实际还需匹配资源。")
