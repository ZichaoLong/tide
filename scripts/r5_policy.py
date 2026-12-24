"""Generate one cumulative research policy on the source machine. Never contact the field."""

import argparse
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pilotlab.r4_campaign import task, following, write
from scripts.r5_return import read
from scripts.remote_site.policy import digest, package_policy
from scripts.remote_site.r5_groups import matches, members_for, name_ok, validate_sets, values


def append_group(plan, snap, spec):
    """Build one immutable candidate panel. No remote imports of PyTorch are needed."""
    from pilotlab.r5_models import describe

    if not isinstance(spec, dict):
        raise ValueError("append needs a group specification")
    if "models" not in spec:
        if set(spec) - {"group", "model_id", "spec"}:
            raise ValueError("use models for a batch or custom recipes")
        spec = dict(group=spec.get("group", "X"), models=[dict(model_id=spec["model_id"], spec=spec["spec"])])
    if set(spec) - {"group", "models", "seeds", "lr", "update_tokens", "priority", "promote", "after",
                    "probe_priority"}:
        raise ValueError("unknown append group option")
    if "probe_priority" in spec and type(spec["probe_priority"]) is not int:
        raise ValueError("invalid probe priority")
    group = spec["group"]
    if not name_ok(group) or group in snap.get("worksets", {}) or group in plan["design"]["groups"]:
        raise ValueError("choose a separate research group")
    if "append-" + group in snap.get("promotions", {}):
        raise ValueError("this selection pool is frozen, use a new group")
    existing = {m["case"]["model_id"] for m in snap["members"].values()} | set(plan["rows"])
    if "promote" in spec and any(m["group"] == group for m in snap["members"].values()):
        raise ValueError("automatic promotion requires a new group")
    models = spec["models"]
    if not isinstance(models, list) or not models:
        raise ValueError("models must be a nonempty list")
    rows, add, inputs = {}, [], []
    for model in models:
        if not isinstance(model, dict) or set(model) - {
            "model_id",
            "spec",
            "lr",
            "update_tokens",
            "priority",
            "seeds",
            "after",
            "recipes",
        }:
            raise ValueError("unknown candidate option")
        key = model["model_id"]
        if not isinstance(key, str) or not key or "/" in key or key in existing or key in rows:
            raise ValueError("choose a fresh model id")
        architecture = dict(model["spec"])
        if architecture.get("family") == "moe":
            top1 = architecture.get("top_k", 2) == 1
            gate = architecture.setdefault(
                "router_gate", "full-softmax-selected" if top1 else "selected-softmax"
            )
            if gate not in (
                ("full-softmax-selected", "legacy-selected-softmax")
                if top1
                else ("full-softmax-selected", "selected-softmax")
            ):
                raise ValueError("invalid MoE gate for the selected top_k")
        row = describe(architecture)
        row.update(embedded_spec=architecture, cohort=group)
        if type(row["window"]) is not int or not 1 <= row["window"] <= plan["default_update_tokens"]:
            raise ValueError("sequence window exceeds the probe update budget")
        opts = {**spec, **model}
        update = opts.get("update_tokens", plan["default_update_tokens"])
        lr = opts.get("lr", plan["default_lr"])
        seeds = opts.get("seeds", [plan["exploration_seed"]])
        after = opts.get("after", [])
        priority = opts.get("priority")
        targets = [plan["stages"][n] for n in ("exploration24", "long96", "continue128")]
        if (
            type(update) is not int
            or update < row["window"]
            or any(n % update for n in targets)
            or type(lr) not in (int, float)
            or not math.isfinite(lr)
            or lr <= 0
            or priority is not None
            and type(priority) is not int
        ):
            raise ValueError("invalid lr, update_tokens or priority")
        if (
            not isinstance(seeds, list)
            or not seeds
            or any(type(v) is not int or not 0 <= v < 2**32 for v in seeds)
            or len(set(seeds)) != len(seeds)
            or set(seeds).intersection(plan["formal_seeds"])
        ):
            raise ValueError("use distinct development seeds outside the reserved formal seeds")
        if not isinstance(after, list) or any(
            t not in snap["members"] or snap["members"][t]["control"] == "withdrawn" for t in after
        ):
            raise ValueError("after must identify registered non-withdrawn tasks")
        row["seeds"] = len(seeds)
        rows[key] = row
        extended = dict(plan, rows={**plan["rows"], key: row})
        probe = task(extended, "probe", key)
        recover = following(extended, probe, "restore")
        if "probe_priority" in spec:
            probe["priority"] = recover["priority"] = spec["probe_priority"]
        tracks = [probe, recover]
        recipes = model.get("recipes", [{}])
        if not isinstance(recipes, list) or not recipes or ("recipes" in model and "promote" in spec):
            raise ValueError("explicit recipes require a nonempty list without automatic selection")
        seen = set()
        for recipe in recipes:
            if not isinstance(recipe, dict) or set(recipe) - {"lr", "sampling_arm", "priority", "long96"}:
                raise ValueError("unknown recipe option")
            rate, arm = recipe.get("lr", lr), recipe.get("sampling_arm")
            rank = recipe.get("priority", priority)
            if (type(rate) not in (int, float) or not math.isfinite(rate) or rate <= 0
                    or arm is not None and arm not in ("sequential", "mix1", "mix4")
                    or rank is not None and type(rank) is not int
                    or type(recipe.get("long96", False)) is not bool):
                raise ValueError("invalid recipe")
            signature = float(rate), arm or "sequential"
            if signature in seen:
                raise ValueError("duplicate training trajectory")
            seen.add(signature)
            for seed in seeds:
                train = task(
                    extended, "exploration24", key, after=[recover["id"], *after], seed=seed, lr=rate,
                    update=update, sampling_arm=arm,
                )
                if rank is not None:
                    train["priority"] = rank
                tracks.append(train)
                inputs.append(train["id"])
                if recipe.get("long96"):
                    child = following(extended, train, "long96")
                    child["priority"] = train["priority"]
                    tracks.append(child)
        for track in tracks:
            track["metadata"]["r4"]["full_parameters"] = row["full_parameters"]
        add.extend(tracks)
    step = dict(add=add)
    if "promote" in spec:
        rule = spec["promote"]
        if not isinstance(rule, dict) or set(rule) - {"criterion", "top", "continue128"}:
            raise ValueError("unknown promotion rule")
        step["promotion"] = dict(
            group=group,
            inputs=sorted(inputs),
            rows=rows,
            criterion=rule.get("criterion", "mean_nll"),
            top=rule.get("top", 1),
            continue128=rule.get("continue128", False),
        )
    return step


def projected(snap, steps):
    """Replay as-yet unacknowledged client additions for conflict checks and selectors."""
    members = {k: dict(v) for k, v in snap["members"].items()}
    sets = dict(snap.get("worksets", {}))
    promotions = dict(snap.get("promotions", {}))
    for step in steps:
        for name, rules in step.get("worksets", {}).items():
            if rules is None:
                sets.pop(name, None)
            else:
                sets[name] = rules
        if "promotion" in step:
            rule = step["promotion"]
            promotions["append-" + rule["group"]] = rule
        for d in step.get("add", []):
            m = d["metadata"]["r4"]
            if d["id"] in members:
                raise ValueError("duplicate task in pending policy")
            members[d["id"]] = dict(
                group=m["cohort"],
                family=m["family"],
                stage=m["stage"],
                case=m["case"],
                line=m["line"],
                state="pending",
                control="active", priority=d.get("priority", 0),
            )
        for k, priority in step.get("priorities", {}).items():
            members[k]["priority"] = priority
        for rule in step.get("prioritize_where", []):
            for k, m in members.items():
                if matches(values(k, m), [rule["where"]]):
                    m["priority"] = rule["priority"]
        for action, status in (("defer", "deferred"), ("resume", "active"), ("withdraw", "withdrawn")):
            for k in step.get(action, []):
                members[k]["control"] = status
        for rule in step.get("withdraw_where", []):
            for k, m in members.items():
                if matches(values(k, m), [rule]):
                    m["control"] = "withdrawn"
    return dict(snap, members=members, worksets=sets, promotions=promotions)


def step_for(plan, snap, operation, where, value=None, embedded=None):
    if plan["batch"] != snap["batch"] or snap["final"] or snap["plan"]["sealed"]:
        raise ValueError("different or closed research batch")
    if snap.get("partial"):
        raise ValueError("发布策略请使用全站累计小表")
    if operation == "append":
        return append_group(plan, snap, embedded)
    if operation == "worksets":
        validate_sets(embedded)
        if set(embedded).intersection(m["group"] for m in snap["members"].values()):
            raise ValueError("工作组和研究组不能同名")
        for name, rules in embedded.items():
            if rules is None and name not in snap.get("worksets", {}):
                raise ValueError("未知工作组 " + name)
        return dict(worksets=embedded)
    worksets = where.get("cohort", [])
    dynamic = any(g in snap.get("worksets", {}) for g in worksets)
    if dynamic:
        ids = set()
        for g in worksets:
            group_ids = members_for(snap, g)
            if not group_ids:
                raise ValueError("未知或空组 " + g)
            ids |= group_ids
        where = {k: v for k, v in where.items() if k != "cohort"}
        where["case"] = sorted(ids.intersection(where.get("case", ids)))
    if not where:
        raise ValueError("choose group, stage, model or task")
    selected = {}
    for k, m in snap["members"].items():
        attrs = dict(cohort=m["group"], stage=m["stage"], model_id=m["case"]["model_id"], case=k)
        if all(attrs[field] in values for field, values in where.items()):
            selected[k] = m
    if not selected:
        raise ValueError("empty selection")
    if operation == "priority":
        if type(value) is not int:
            raise ValueError("priority needs --value")
        if dynamic:
            return dict(priorities={k: value for k in selected})
        return dict(prioritize_where=[dict(where=where, priority=value)])
    if operation == "withdraw":
        if dynamic:
            return dict(withdraw=sorted(selected))
        return dict(withdraw_where=[where])
    if operation in ("defer", "resume"):
        mode = "active" if operation == "defer" else "deferred"
        keys = [k for k, m in selected.items() if m["control"] == mode and m["state"] != "accepted"]
        if not keys:
            raise ValueError("no eligible member in this return")
        return {operation: sorted(keys)}
    if operation != "extend":
        raise ValueError("unknown operation")
    # Keep both the crossover and the optional long block within their registered ceilings.
    counts = dict(plan["limits"]["extension_trajectories"])
    pending = []
    for k, m in selected.items():
        c = m["case"]
        if m["stage"] not in counts or m["control"] != "active" or m["state"] != "accepted":
            raise ValueError("select accepted active batch96 or formal96 trajectories")
        parent = dict(id=k, metadata=dict(r4=dict(case=c)))
        a = following(plan, parent, "extend192")
        b = following(plan, a, "extend384")
        if a["id"] in snap["members"] or b["id"] in snap["members"]:
            raise ValueError("already extended " + k)
        pending.extend([a, b])
        counts[m["stage"]] -= 1
    for m in snap["members"].values():
        if m["stage"] == "extend192":
            original = snap["members"][m["case"]["parent_task"]]
            counts[original["stage"]] -= 1
    if min(counts.values()) < 0:
        raise ValueError("registered long-training allowance exceeded")
    return dict(add=pending)


def build(plan, snap, operation, where, value=None, embedded=None, previous=None):
    if snap.get("partial"):
        raise ValueError("发布策略请使用全站累计小表")
    old = (previous or {}).get("steps", [])
    hashes = [digest(s) for s in old]
    if hashes[: len(snap["policies"])] != snap["policies"]:
        raise ValueError("missing or divergent previous cumulative policy")
    snap = projected(snap, old[len(snap["policies"]) :])
    changes = step_for(plan, snap, operation, where, value, embedded)
    return package_policy(
        changes, batch=snap["batch"], baseline=snap["baseline"], site=snap["site"], previous=previous
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("snapshot", type=Path)
    p.add_argument(
        "action", choices=("worksets", "append", "extend", "priority", "defer", "resume", "withdraw")
    )
    for name in ("group", "stage", "model", "task"):
        p.add_argument("--" + name, action="append")
    p.add_argument("--research", type=Path, default=ROOT / "docs/evidence/r5/research.json")
    p.add_argument("--spec", type=Path, help="JSON candidate panel or workset definitions")
    p.add_argument("--previous", type=Path)
    p.add_argument("--value", type=int)
    p.add_argument("--preview", action="store_true", help="只预览影响，不生成策略文件")
    p.add_argument("--output", type=Path)
    a = p.parse_args()
    if a.preview == bool(a.output):
        p.error("使用 --preview 或 --output 文件")
    if a.output and a.output.exists() or bool(a.spec) != (a.action in ("append", "worksets")):
        p.error("use a fresh output and provide --spec only for append and worksets")
    selectors = {
        k: v for k, v in dict(cohort=a.group, stage=a.stage, model_id=a.model, case=a.task).items() if v
    }
    if a.action in ("worksets", "append") and selectors:
        p.error("this operation uses only --spec")
    policy = build(
        json.loads(a.research.read_bytes()),
        read(a.snapshot),
        a.action,
        selectors,
        a.value,
        json.loads(a.spec.read_bytes()) if a.spec else None,
        json.loads(a.previous.read_bytes()) if a.previous else None,
    )
    snapshot = read(a.snapshot)
    snapshot = projected(snapshot,policy["steps"][len(snapshot["policies"]):-1])
    change = policy["steps"][-1]
    direct = set(change.get("priorities",{}))
    for op in ("withdraw","resume","defer"):
        direct.update(change.get(op,()))
    rules = change.get("withdraw_where", []) + [r["where"] for r in change.get("prioritize_where",[])]
    from collections import Counter
    direct.update(k for k,m in snapshot["members"].items() if matches(values(k,m),rules))
    counts = Counter(snapshot["members"][k]["state"] for k in direct)
    print("本次快照命中", len(direct), "项", dict(counts), "后续自动任务沿用条件" if rules else "按冻结成员")
    if a.action == "priority":
        tiers = Counter(snapshot["members"][k].get("priority") for k in direct)
        print("当前优先级及项数",dict(tiers),"拟改为",a.value,"，已接受结果保持不变")
    if change.get("add"):
        print("追加", len(change["add"]), "项", dict(Counter(d["metadata"]["r4"]["stage"] for d in change["add"])))
    if change.get("worksets"):
        preview = projected(snapshot,[change])
        for name,ruleset in change["worksets"].items():
            print(name, "删除分组" if ruleset is None else f"当前覆盖 {len(members_for(preview,name))} 项")
    if a.action == "withdraw":
        descendants = set(direct)
        while True:
            new = {k for k,m in snapshot["members"].items() if m["case"].get("parent_task") in descendants
                   and m["state"] != "accepted"} - descendants
            if not new:
                break
            descendants.update(new)
        print("另有已知父子依赖",len(descendants-direct),"项，完整依赖及新增成员以现场为准")
    if a.output:
        write(a.output, policy)
    print(
        "累计策略",
        len(policy["steps"]),
        a.action,
        selectors,
        "新增",
        len(policy["steps"][-1].get("add", [])),
    )
