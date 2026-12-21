"""Generate one cumulative research policy on the source machine. Never contact the field."""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pilotlab.r4_campaign import task, following, write
from scripts.remote_site.policy import digest, package_policy
from scripts.r5_return import read


def step_for(plan, snap, operation, where, value=None, embedded=None):
    if plan["batch"] != snap["batch"] or snap["final"] or snap["plan"]["sealed"]:
        raise ValueError("different or closed research batch")
    if operation == "append":
        from pilotlab.r5_models import describe

        key = embedded["model_id"]
        spec = embedded["spec"]
        ids = {m["case"]["model_id"] for m in snap["members"].values()}
        if key in plan["rows"] or key in ids or not key or "/" in key:
            raise ValueError("choose a fresh model id")
        row = describe(spec)
        group = embedded.get("group", "X")
        if group in plan["design"]["groups"] or not group.isalnum():
            raise ValueError("appended specimens need their own group")
        if row["window"] > plan["default_update_tokens"]:
            raise ValueError("a complete window must fit one update")
        row.update(embedded_spec=spec, cohort=group, seeds=1)
        plan = dict(plan, rows={**plan["rows"], key: row})
        probe = task(plan, "probe", key)
        recover = following(plan, probe, "restore")
        train = task(plan, "exploration24", key, after=[recover["id"]])
        return dict(add=[probe, recover, train])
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
        return dict(prioritize_where=[dict(where=where, priority=value)])
    if operation == "withdraw":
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
    old = (previous or {}).get("steps", [])
    hashes = [digest(s) for s in old]
    if hashes[: len(snap["policies"])] != snap["policies"]:
        raise ValueError("missing or divergent previous cumulative policy")
    if operation in ("append", "extend") and len(hashes) != len(snap["policies"]):
        raise ValueError("refresh the return before appending more work")
    changes = step_for(plan, snap, operation, where, value, embedded)
    return package_policy(
        changes, batch=snap["batch"], baseline=snap["baseline"], site=snap["site"], previous=previous
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("snapshot", type=Path)
    p.add_argument("action", choices=("append", "extend", "priority", "defer", "resume", "withdraw"))
    for name in ("group", "stage", "model", "task"):
        p.add_argument("--" + name, action="append")
    p.add_argument("--research", type=Path, default=ROOT / "docs/evidence/r5/research.json")
    p.add_argument("--spec", type=Path, help="new specimen, including model_id, spec and optional group")
    p.add_argument("--previous", type=Path)
    p.add_argument("--value", type=int)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    if a.output.exists() or bool(a.spec) != (a.action == "append"):
        p.error("use a fresh output and provide --spec only for append")
    selectors = {
        k: v for k, v in dict(cohort=a.group, stage=a.stage, model_id=a.model, case=a.task).items() if v
    }
    if a.action == "append" and selectors:
        p.error("append uses only --spec")
    policy = build(
        json.loads(a.research.read_bytes()),
        read(a.snapshot),
        a.action,
        selectors,
        a.value,
        json.loads(a.spec.read_bytes()) if a.spec else None,
        json.loads(a.previous.read_bytes()) if a.previous else None,
    )
    write(a.output, policy)
    print(
        "累计策略",
        len(policy["steps"]),
        a.action,
        selectors,
        "新增",
        len(policy["steps"][-1].get("add", [])),
    )
