"""Portable cumulative site policy packages, replayed against the site's journal."""

import hashlib
import json
from functools import lru_cache
from pathlib import Path

if __package__:
    from .r5_groups import definitions, validate_sets, validate_promotion
else:
    from r5_groups import definitions, validate_sets, validate_promotion

SCHEMA = "tide.site.policy.v1"
OPERATIONS = {"add", "priorities", "prioritize_where", "defer", "resume", "withdraw", "withdraw_where", "worksets", "promotion"}
SELECTORS = {"model_id", "stage", "cohort", "line", "case"}


def digest(value):
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode()).hexdigest()


def validate(package, *, batch, baseline, site):
    if (not isinstance(package, dict) or package.get("schema") != SCHEMA or
            (package.get("batch"), package.get("baseline"), package.get("site")) != (batch, baseline, site)):
        raise ValueError("策略包与本批基线或站点不同")
    body = {k: v for k, v in package.items() if k != "sha256"}
    if package.get("sha256") != digest(body):
        raise ValueError("策略包内容摘要不同")
    steps = package.get("steps")
    if not isinstance(steps, list) or not steps:
        raise ValueError("累计策略缺少变更")
    for step in steps:
        if isinstance(step, dict) and "seal" in step:
            raise ValueError("正式封存请用 job.py seal --output 文件，先完成验收及科研裁决")
        if not isinstance(step, dict) or not step or set(step) - OPERATIONS:
            raise ValueError("未知策略操作")
        if "add" in step and not isinstance(step["add"], list):
            raise ValueError("add 需要完整任务数组")
        if any(not isinstance(t, dict) or not isinstance(t.get("id"), str) or not t["id"] or
               not isinstance(t.get("variants"), list) or not t["variants"] for t in step.get("add", [])):
            raise ValueError("每个新任务需要非空 id 和 variants")
        if "worksets" in step:
            validate_sets(step["worksets"])
        if "promotion" in step:
            validate_promotion(step["promotion"], step.get("add", []))
        for field in ("defer", "resume", "withdraw"):
            keys = step.get(field, [])
            if not isinstance(keys, list) or not all(isinstance(k, str) and k for k in keys) or len(set(keys)) != len(keys):
                raise ValueError(field + " 需要没有重复的任务名称列表")
        explicit = step.get("priorities", {})
        if not isinstance(explicit, dict) or not all(isinstance(k, str) and k and type(v) is int for k, v in explicit.items()):
            raise ValueError("priorities 需要任务名到整数的映射")
        rules = step.get("withdraw_where", [])
        priorities = step.get("prioritize_where", [])
        if not isinstance(rules, list) or not isinstance(priorities, list):
            raise ValueError("withdraw_where 和 prioritize_where 需要条件列表")
        for policy in priorities:
            if not isinstance(policy, dict) or set(policy) != {"where", "priority"} or type(policy["priority"]) is not int:
                raise ValueError("prioritize_where 每项需要 where 条件和整数 priority")
        rules = [*rules, *(p["where"] for p in priorities)]
        for rule in rules:
            if not isinstance(rule, dict) or not rule or set(rule) - SELECTORS:
                raise ValueError("撤项条件需要 model_id/stage/cohort/line/case 的非空组合")
            for value in rule.values():
                values = value if isinstance(value, list) else [value]
                if not values or not all(isinstance(v, str) and v for v in values):
                    raise ValueError("撤项条件的值应为名称或非空名称列表")
    definitions(steps)
    return steps


def package_policy(changes, *, batch, baseline, site, previous=None):
    steps = [] if previous is None else validate(previous, batch=batch, baseline=baseline, site=site)
    body = dict(schema=SCHEMA, batch=batch, baseline=baseline, site=site, steps=[*steps, changes])
    package = dict(body, sha256=digest(body))
    validate(package, batch=batch, baseline=baseline, site=site)
    return package


def matches(task, rule):
    meta = task.get("metadata", {}).get("r4", {})
    values = dict(meta)
    if isinstance(values.get("case"), dict):
        values["case"] = values["case"].get("id")
    return all(values.get(k) in (v if isinstance(v, list) else [v]) for k, v in rule.items())


def matches_withdrawal(task, rules):
    return any(matches(task, rule) for rule in rules)


def future_priority(task, rules):
    for policy in reversed(rules):
        if matches(task, policy["where"]):
            return policy["priority"]
    return task.get("priority", 0)


def applied_policies(state, plan=None):
    if plan is None:
        if not (Path(state) / "site-policy").exists():
            return []
        from runqlib.work_ledger import Journal
        plan = Journal(state).plan()
    ids = [r["id"] for r in plan["changes"] if r["id"].startswith("site-policy-")]
    return [_committed_step(Path(state), n, key) for n, key in enumerate(ids, 1)]


@lru_cache(maxsize=None)
def _committed_step(state, n, key):
    # Read each immutable request once per controller, not once per status update.
    path = state / "site-policy" / f"{n}.request.json"
    rec = json.loads(path.read_bytes())
    if rec["changes"]["id"] != key or key != f"site-policy-{n}-{digest(rec['step'])}":
        raise ValueError("现场策略与清单修订不一致")
    return rec["step"]


def withdrawal_rules(state, plan=None):
    return [rule for step in applied_policies(state, plan) for rule in step.get("withdraw_where", [])]


def priority_rules(state, plan=None):
    return [rule for step in applied_policies(state, plan) for rule in step.get("prioritize_where", [])]


def apply(root, state, source, program):
    from rank import read
    from result_contract import validate_contract
    from runqlib.shared_io import atomic_json, locked
    from runqlib.work_ledger import Journal
    from site_workload import project
    from task_codes import short_code

    package = json.loads(Path(source).read_bytes())
    site = read(state / "site.json")
    steps = validate(package, batch=site["batch"], baseline=site["base"], site=site["site"])
    directory = state / "site-policy"
    j = Journal(state)
    if not j.raw.get("rolling"):
        raise ValueError("固定工作集未启用 rolling")
    with locked(directory / "apply.lock"):
        receipts = []
        for number, step in enumerate(steps, 1):
            summed = digest(step)
            receipt = directory / f"{number}.json"
            existing = read(receipt)
            if existing:
                if existing["digest"] != summed:
                    raise ValueError(f"策略第 {number} 项与已应用修订冲突")
                receipts.append(existing)
                continue
            # The policy lock fixes the manual prefix. Use one journal snapshot even
            # when replaying a large append after its commit but before the receipt.
            head = j.plan()
            change = dict(step)
            change.pop("worksets", None)
            change.pop("promotion", None)
            if step.get("worksets") or step.get("add"):
                groups = {t["metadata"].get("r4", {}).get("cohort") for t in
                          [*j.config["tasks"].values(), *step.get("add", [])]}
                sets, _ = definitions(steps[:number])
                if groups.intersection(sets):
                    raise ValueError("工作组名称与研究组重复")
            selectors = change.pop("withdraw_where", [])
            priorities = change.pop("prioritize_where", [])
            if priorities:
                updates = {k: future_priority(t, priorities) for k, t in j.config["tasks"].items()
                           if any(matches(t, policy["where"]) for policy in priorities)}
                change["priorities"] = dict(updates, **change.get("priorities", {}))
            if selectors:
                selected = [k for k, desc in j.config["tasks"].items() if matches_withdrawal(desc, selectors)]
                change["withdraw"] = sorted(set(change.get("withdraw", [])) | set(selected))
            if step.get("add"):
                add = step["add"]
                prior = [*priority_rules(state, head), *priorities]
                withdrawals = [*withdrawal_rules(state, head), *selectors]
                add = [dict(t, priority=future_priority(t, prior)) for t in add]
                for task in add:
                    validate_contract(task.get("metadata", {}))
                    if matches_withdrawal(task, withdrawals):
                        raise ValueError("新增任务匹配已发布撤项条件 " + task["id"])
                names = [*j.config["tasks"], *(t["id"] for t in add)]
                if len({short_code(name) for name in names}) != len(set(names)):
                    raise ValueError("任务短码冲突")
                owners = {t["id"]: site["site"] for t in add}
                change["add"] = project(dict(tasks=add, rolling=True), owners, site["site"], program["implementation"])["tasks"]
            # Keep the exact request across death between the runq commit and its
            # field receipt. Concurrent scientific decisions may consume the proposed base.
            intent = directory / f"{number}.request.json"
            request = read(intent)
            if request and request["digest"] != summed:
                if any(v["id"] == request["changes"]["id"] for v in j.plan()["changes"]):
                    raise ValueError(f"策略第 {number} 项与已提交的变更冲突")
                request = None
            for _ in range(12):
                if request is None:
                    request = dict(digest=summed, step=step,
                                   changes=dict(change, id=f"site-policy-{number}-{summed}", base=j.plan()["revision"]))
                    atomic_json(intent, request)
                try:
                    result = j.revise(request["changes"])
                except ValueError:
                    plan = j.plan()
                    if any(v["id"] == request["changes"]["id"] for v in plan["changes"]):
                        raise
                    if request["changes"]["base"] == plan["revision"]:
                        intent.unlink(missing_ok=True)
                        raise
                    request = None
                else:
                    break
            else:
                raise ValueError("策略应用竞争超过重试次数，可重放同一包")
            rec = dict(sequence=number, digest=summed, receipt=result)
            atomic_json(receipt, rec)
            receipts.append(rec)
        from field_status import publish
        publish(state, j, j.plan(), root)
        return dict(policy_sha256=package["sha256"], steps=len(steps), workload_revision=j.plan()["revision"],
                    receipts=receipts)
