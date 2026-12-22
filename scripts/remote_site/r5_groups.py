"""Pure, portable R5 group definitions for the coordinator, client and return tool."""

import hashlib
import json
import re

FIELDS = {"cohort", "stage", "model_id", "case", "line", "family", "sampling_arm"}


def with_sampling(sets, cases):
    """Keep the original A/C membership and expose a separate, overlapping fixed view."""
    arms = sorted({c["sampling_arm"] for c in cases if "sampling_arm" in c})
    return dict(sets, mix=[dict(stage="batch96", sampling_arm=arms)]) if arms else sets


def group_detail(name, member):
    return member["case"]["sampling_arm"] if name == "mix" else member["stage"]


def name_ok(name):
    return (
        isinstance(name, str)
        and bool(re.fullmatch(r"[\w][\w.-]{0,63}", name))
        and name not in set("ABCDEFGH")
        and name != "mix"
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
