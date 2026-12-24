"""Pure, portable R5 group definitions for the coordinator, client and return tool."""

import math
import hashlib
import json
import re

FIELDS = {"cohort", "stage", "model_id", "case", "line", "family", "sampling_arm"}


RESERVED = {"mix", "mix-first", "batch", "baseline", "mechanism", "long"}
PURPOSE = {"baseline": "Dense 与 MoE 基线", "mechanism": "八组固定面板主种子",
           "mix-first": "首种子采样对照", "mix": "双种子采样对照",
           "batch": "批量与采样", "long": "近期长任务快照",
           "J": "新增 35 种配置的探索", "recipe": "采样顺序 × 学习率",
           "receive": "拓扑 × 宽度 × 打分 × 接收", "route": "局部与全局 Top-1",
           "follow": "预定的 24 → 96 Mi 接续"}


def with_sampling(sets, cases, panels=(), long=()):
    """Keep the original A/C membership and expose a separate, overlapping fixed view."""
    cases = [c for c in cases if "model" not in c]
    arms = sorted({c["sampling_arm"] for c in cases if "sampling_arm" in c})
    if not arms:
        return sets
    first = min(c["seed"] for c in cases if "sampling_arm" in c)
    out = dict(sets, mix=[dict(stage="batch96", sampling_arm=arms)],
               baseline=[dict(cohort="A", stage="exploration24")], batch=[dict(stage="batch96")])
    out["mix-first"] = [dict(stage="batch96", sampling_arm=arms, seed=first)]
    if panels:
        out["mechanism"] = [dict(stage="exploration24", model_id=sorted(panels), seed=5011)]
    if long:
        out["long"] = [dict(case=sorted(long))]
    return out


def group_detail(name, member):
    return member["case"]["sampling_arm"] if name in ("mix", "mix-first") else member["stage"]


def name_ok(name):
    return (
        isinstance(name, str)
        and bool(re.fullmatch(r"[\w][\w.-]{0,63}", name))
        and name not in set("ABCDEFGH")
        and name not in RESERVED
    )


def validate_sets(changes):
    if not isinstance(changes, dict) or not changes:
        raise ValueError("工作组定义不能为空")
    for name, rules in changes.items():
        if not name_ok(name):
            raise ValueError("工作组名称无效或与冻结组重复")
        if rules is None:
            continue
        if not isinstance(rules, list) or not rules:
            raise ValueError("工作组需要至少一条筛选规则")
        for rule in rules:
            if not isinstance(rule, dict) or not rule or set(rule) - FIELDS:
                raise ValueError("工作组规则需要 cohort/stage/model_id/case/line/family/sampling_arm 的组合")
            for value in rule.values():
                items = value if isinstance(value, list) else [value]
                if not items or not all(isinstance(s, str) and s for s in items):
                    raise ValueError("工作组条件需为名称或非空名称列表")


def definitions(steps):
    sets, promotions = {}, {}
    for step in steps:
        for name, rules in step.get("worksets", {}).items():
            if rules is None:
                sets.pop(name, None)
            else:
                sets[name] = rules
        if "promotion" in step:
            rule = step["promotion"]
            key = "append-" + rule["group"]
            if key in promotions:
                raise ValueError("追加研究组不能重复定义选方 " + key)
            promotions[key] = rule
    return sets, promotions


def values(task, member):
    case = member["case"]
    return dict(
        case=task,
        seed=case.get("seed"),
        cohort=member["group"],
        model_id=case["model_id"],
        stage=member["stage"],
        sampling_arm=case.get("sampling_arm"),
        line=member.get("line"),
        family=member.get("family") or case.get("model", {}).get("family"),
    )


def matches(attrs, rules):
    return any(
        all(attrs.get(k) in (v if isinstance(v, list) else [v]) for k, v in rule.items()) for rule in rules
    )


def names_for(task, member, worksets):
    attrs = values(task, member)
    return [name for name, rules in worksets.items() if matches(attrs, rules)]


def members_for(body, group):
    if group is None:
        return set(body["members"])
    rules = body.get("worksets", {}).get(group)
    if rules is not None:
        return {k for k, m in body["members"].items() if matches(values(k, m), rules)}
    return {k for k, m in body["members"].items() if m["group"] == group}


def validate_promotion(rule, additions):
    if not isinstance(rule, dict) or set(rule) != {
        "group",
        "criterion",
        "top",
        "continue128",
        "rows",
        "inputs",
    }:
        raise ValueError("追加选方字段不完整")
    group = rule["group"]
    rows = rule["rows"]
    if (
        not name_ok(group)
        or rule["criterion"] not in ("mean_nll", "mean_activity")
        or type(rule["continue128"]) is not bool
        or not isinstance(rows, dict)
        or type(rule["top"]) is not int
        or not 1 <= rule["top"] <= len(rows)
    ):
        raise ValueError("追加选方组名、排序指标或名额无效")
    tasks = {
        d["id"]: d["metadata"]["r4"] for d in additions if d["metadata"]["r4"]["stage"] == "exploration24"
    }
    if not tasks or sorted(tasks) != rule["inputs"] or set(rows) != {m["model_id"] for m in tasks.values()}:
        raise ValueError("选方输入必须覆盖本次追加的完整探索组")
    seeds = {name: set() for name in rows}
    recipes = set()
    for m in tasks.values():
        c = m["case"]
        name = m["model_id"]
        row = rows[name]
        sha = hashlib.sha256(
            json.dumps(
                c["model"], ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
            ).encode()
        ).hexdigest()
        if (
            m["cohort"] != group
            or row["cohort"] != group
            or c["model_id"] != name
            or row["embedded_spec"] != c["model"]
            or row["model_sha256"] != sha
            or row["window"] != c["sequence_length"]
            or row["family"] != m["family"]
            or c["evaluation_split"] != "selection"
            or c["seed"] in seeds[name]
        ):
            raise ValueError("选方候选组或开发种子无效")
        seeds[name].add(c["seed"])
        recipes.add(
            tuple(c[k] for k in ("corpus", "target_tokens", "update_tokens", "sequence_length", "lr"))
        )
    if (
        len(recipes) != 1
        or len({tuple(sorted(x)) for x in seeds.values()}) != 1
        or any(len(s) != rows[k]["seeds"] for k, s in seeds.items())
    ):
        raise ValueError("组内自动选方需要相同配方、窗口及开发种子集合")


def panel_models(design):
    return sorted({m for name, members in design.get("fixed_groups", {}).items()
                   if name.startswith("panel-") for m in members})


def validate_point(p, case, generation):
    if (p["at"] not in [round(n*2**20) for n in case["observe_mi"]]
            or p["step"] * case["update_tokens"] != p["at"]
            or not case["start_tokens"] < p["at"] <= case["target_tokens"]
            or p["tokens"] != min(16384, case["evaluation_tokens"])
            or p["split"] != "selection" or not p["coverage"]
            or not 1 <= p["generation"] <= generation or p["world"] < 1
            or not math.isfinite(p["nll"]) or not math.isclose(p["nll_sum"], p["nll"]*p["tokens"])):
        raise ValueError("无效的里程碑 " + case["id"])


def milestone_gate(body, group, mi):
    if not group or type(mi) is not int or mi <= 0:
        raise ValueError("请指定工作组和正整数 Mi")
    ids = members_for(body, group)
    if group in set("ABCDEFGHJ"):
        ids = {k for k in ids if body["members"][k]["stage"] == "exploration24"}
    if not ids:
        raise ValueError("本组没有已登记的比较轨迹")
    missing, coverage = [], {}
    for k in sorted(ids):
        m = body["members"][k]
        p = next((p for p in m.get("milestones", []) if p["at"] == mi * 2**20), None)
        if not p or m["control"] == "withdrawn":
            missing.append(k)
            continue
        validate_point(p, m["case"], m["generation"])
        pair = m["case"]["corpus"], m["case"]["sequence_length"], p["tokens"]
        if coverage.setdefault(pair, p["coverage"]) != p["coverage"]:
            raise ValueError("同口径里程碑评估覆盖不同")
    if missing:
        raise ValueError(f"{group} {mi} Mi 仍缺 {len(missing)}/{len(ids)} 项，去掉 --at-mi 可带回部分结果")


def progress_board(tasks, heads, controls, sets, coverage):
    """Field counts cover fixed exploration trajectories and the current working sets."""
    board = {}
    detail = {}
    for key, task in tasks.items():
        m = task["metadata"]["r4"]
        c, group, stage = m["case"], m["cohort"], m["stage"]
        names = names_for(key, dict(group=group, stage=stage, case=c, family=m["family"],
                                    line=m.get("line")), sets)
        if stage == "exploration24":
            names.append(group)
        row = heads.get(key, {})
        cancelled = controls.get(key, {}).get("status") == "withdrawn"
        g, saved = coverage.get(key, [0, 0])
        if g != row.get("generation") or cancelled:
            saved = 0
        if row.get("state") == "accepted" and not cancelled:
            saved = c["target_tokens"]
        for name in names:
            counts = board.setdefault(name, dict(total=0, withdrawn=0, accepted=0, points={}))
            counts["total"] += 1
            counts["withdrawn"] += int(cancelled)
            counts["accepted"] += int(row.get("state") == "accepted" and not cancelled)
            points = [mi for mi in c.get("observe_mi", ()) if c["start_tokens"] < mi*2**20 <= c["target_tokens"]
                      and (mi*2**20) % c["update_tokens"] == 0]
            for mi in points:
                counts["points"][str(mi)] = counts["points"].get(str(mi), 0) + int(saved >= mi*2**20)
            if name in ("mix", "mix-first", "batch", "mechanism", "baseline", "recipe", "receive", "route", "follow"):
                arm = c.get("sampling_arm", str(c["update_tokens"]))
                if group == "J":
                    label = "seq" if arm == "sequential" else arm
                    arm = f'{label}/{c["lr"]:.0e}'.replace("e-0", "e-")
                detail.setdefault(name, {}).setdefault(f'{c["model_id"]} s{c["seed"]}', {})[arm] = (
                    "撤" if cancelled else max((mi for mi in points if saved >= mi*2**20), default=0))
    for counts in board.values():
        ps = counts["points"]
        reached = [float(mi) for mi, n in ps.items() if n == counts["total"]]
        counts["through"] = max(reached, default=0)
        pending = [mi for mi in ps if float(mi) > counts["through"]]
        if pending:
            mi = min(pending, key=float)
            counts["next"] = mi
            counts["missing"] = counts["total"]-ps[mi]
    return board, detail
