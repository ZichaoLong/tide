"""Partial, stage-complete and final site receipts with monotone offline import."""

from collections import Counter
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import re
import tempfile
import time

from decisions import hook
from policy import applied_policies
from rank import key as task_digest, read
from result_contract import accepted_fields, validate_contract
from results import accepted_row, seal as digest
from site_metrics import write

SCHEMA = "tide.site.snapshot.v1"
IMPORT = "tide.site.import.v1"


def load_return(path):
    path = Path(path)
    if path.suffix != ".gz":
        return read(path)
    try:
        with gzip.open(path, "rt", encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        return None


def write_return(path, value):
    path = Path(path)
    if path.suffix != ".gz":
        write(path, value)
        return
    from runqlib.shared_io import ensure_directory, set_file_mode
    from install import sync

    ensure_directory(path.parent)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        temp = Path(f.name)
        try:
            set_file_mode(f.fileno(), path.parent)
            with gzip.GzipFile(filename="", mode="wb", fileobj=f, compresslevel=5, mtime=0) as zipped:
                with io.TextIOWrapper(zipped, encoding="utf-8") as out:
                    json.dump(value, out, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
            f.flush()
            os.fsync(f.fileno())
            os.replace(temp, path)
            sync(path.parent)
        finally:
            temp.unlink(missing_ok=True)


def signed(value):
    return dict(value, sha256=digest(value))


def checked(value, schema):
    if not isinstance(value, dict) or value.get("schema") != schema:
        raise ValueError(f"需要 {schema} 文件")
    body = {k: v for k, v in value.items() if k != "sha256"}
    if digest(body) != value.get("sha256"):
        raise ValueError("回执内容摘要不同")
    return value


def contract(task):
    meta = task.get("metadata", {})
    kind = validate_contract(meta)
    return dict(kind=kind, fields=meta.get("result_fields", []), equals=meta.get("result_equals", {}),
                r4=meta.get("r4", {}), variants={v["id"]: v.get("nodes", 1) * max(1, v.get("chips", 1))
                                                 for v in task["variants"]})


def active_plan(journal):
    if journal.raw.get("rolling"):
        return journal.plan()
    identifier = read(journal.path / "batch-id.json", {}).get("id")
    return dict(revision=0, head=None, sealed=True, changes=[], controls={},
                batch_id=identifier, base_digest=digest(journal.raw))


def coverage(members):
    counts = {}
    for member in members.values():
        stage = member["contract"]["r4"].get("stage") or "default"
        row = counts.setdefault(stage, Counter())
        row["total"] += 1
        status = member["control"]
        row[status if status != "active" else member["state"]] += 1
    return {stage: dict(row) for stage, row in sorted(counts.items())}


def release_manifests(root, rows):
    manifests = {}
    legacy = None
    for row in rows.values():
        release = row["release"]
        if release is None:
            if legacy is None:
                legacy = {}
                for path in (root / "programs").glob("*/identity.json"):
                    info = read(path)
                    key = (info["revision"], info["application_sha256"], info["implementation"], info["runq"])
                    legacy[key] = path.parent.name
            release = legacy.get((row["program_revision"], row["application_sha256"], row["implementation"], row["runq_commit"]))
            row["release"] = release
        if not isinstance(release, str) or not re.fullmatch(r"[a-f0-9]{64}", release):
            raise ValueError("接受代次缺少可核验的程序发行")
        if release not in manifests:
            data = (root / "programs" / release / "site-release.json").read_bytes()
            if hashlib.sha256(data).hexdigest() != release:
                raise ValueError("已安装的程序清单摘要不符 " + release)
            manifests[release] = json.loads(data)
    return manifests


def export(root, state, attempts, output, *, stage=None, final=False):
    from runqlib.work_ledger import Journal

    # A decision already published here can only refer to results accepted
    # before the following reads. Later decisions belong to the next return.
    decisions = {p.name: read(p) for p in sorted((state / "r4-decisions").glob("*.json"))}
    journal = Journal(state)
    site = read(state / "site.json")
    plan = active_plan(journal)
    members, rows = {}, {}
    for task, descriptor in journal.config["tasks"].items():
        head = journal.get(task)
        adjustment = plan["controls"].get(task, {})
        control = adjustment.get("status", "active")
        rec = dict(revision=head["revision"], generation=head["generation"], state=head["state"],
                   control=control, priority=adjustment.get("priority", descriptor.get("priority", 0)),
                   contract=contract(descriptor))
        if head.get("reason"):
            rec["reason"] = str(head["reason"])[:400]
        if head.get("capacity_failures"):
            environments = {}
            if head.get("capacity_budget_start"):
                rec["capacity_retry"] = dict(start=head["capacity_budget_start"],
                                             floor=head.get("capacity_floor", 0),
                                             evidence=head.get("capacity_evidence_start", 0))
            rec["capacity_failures"] = [
                dict(generation=e["generation"], variant=e["variant"], tier=e["level"], kind=e["kind"],
                     environment=environments.setdefault(digest(e["labels"]), len(environments) + 1),
                     chip=e["labels"].get("chip_model"), capacity_mib=e["labels"].get("chip_capacity_mib"))
                for e in head["capacity_failures"]
            ]
        if head["state"] == "blocked":
            error = read(state / "errors" / task_digest(task) / f"{head['generation']}.json", {})
            if error:
                rec["error"] = {k: error[k] for k in ("category", "short", "rank", "phase", "revision")
                                if k in error}
        case = rec["contract"]["r4"].get("case") or {}
        if head["state"] == "running" and isinstance(case,dict) and case.get("study") == "R5":
            try:
                preview = read(journal.attempt(head) / "metrics/preview.json", {})
                if (preview.get("task") == task and preview.get("generation") == head["generation"]
                        and preview.get("plan_sha256") == digest(case) and isinstance(preview.get("curve"),list)):
                    rec["provisional_curve"] = preview["curve"]
            except (OSError,ValueError,AttributeError):
                pass
        members[task] = rec
        if head["state"] == "accepted":
            rows[task] = accepted_row(journal, task, descriptor, head, attempts, site)
    counts = coverage(members)
    pending = [task for task, m in members.items()
               if (stage is None or (m["contract"]["r4"].get("stage") or "default") == stage)
               and m["control"] != "withdrawn" and m["state"] != "accepted"]
    if stage or final:
        gates = hook(root, state, "stage_pending", stage)
        if gates:
            raise ValueError("科研裁决尚未完成 " + json.dumps(gates[:8], ensure_ascii=False))
        if stage and stage not in counts and stage not in hook(root, state, "stages"):
            raise ValueError("此阶段当前没有已登记的成员 " + stage)
        if stage and stage not in counts:
            counts[stage] = {"total": 0}
        if pending:
            raise ValueError(f"还有 {len(pending)} 项未接受 " + ", ".join(pending[:8]))
    programs = release_manifests(root, rows)
    if journal.raw.get("rolling") and journal.plan()["revision"] != plan["revision"]:
        raise ValueError("导出期间任务清单有更新，请重试")
    policies = applied_policies(state, plan)
    body = dict(schema=SCHEMA, batch=site["batch"], baseline=site["base"], site=site["site"],
                implementation=site["implementation"], sampled_at=time.time(), complete_stage=stage, final=final,
                coverage=counts, members=members, tasks=rows, decisions=decisions, policies=policies, programs=programs)
    if site["batch"].startswith("tide-r5-"):
        from r5_telemetry import capture
        from r5_storage import compact
        from r5_groups import panel_models
        body["scheduling"] = capture(journal, members, rows)
        storage = compact(state)
        if storage:
            body["scheduling"]["storage"] = storage
        body["panels"] = panel_models(read(root / "base/inputs/research.json")["design"])
    def attach_plan(plan):
        body["plan"] = {k: plan[k] for k in ("revision", "head", "sealed", "changes", "batch_id", "base_digest")}
        body["records"] = [read(state / "plan/revisions" / (r["head"] + ".json")) for r in plan["changes"]]
    attach_plan(plan)
    hook(root, state, "validate_return", snapshot=body)
    if final and journal.raw.get("rolling") and not plan["sealed"]:
        journal.revise(dict(id=f"site-final-{plan['revision']}", base=plan["revision"], seal=True))
        plan = journal.plan()
        attach_plan(plan)
    value = signed(body)
    write_return(output, value)
    return dict(file=str(output), sha256=value["sha256"], workload_revision=plan["revision"], final=final,
                tasks=len(rows), total=len(members), coverage=counts, bytes=output.stat().st_size)


def validate(snapshot, expected, base_tasks):
    value = checked(snapshot, SCHEMA)
    if any(value.get(k) != expected[k] for k in ("batch", "baseline", "implementation")):
        raise ValueError("返回的批次、基线或科研实现与本地发行不符")
    site = value["site"]
    owners = expected["owners"]
    if site not in (set(owners.values()) or {"site"}):
        raise ValueError("返回了未登记站点")
    members = value["members"]
    original = {key for key, owner in owners.items() if owner == site}
    if not original <= members.keys() or (not expected["rolling"] and set(members) != original):
        raise ValueError("范围与本站初始任务名单不符")
    if set(members) & (owners.keys() - original):
        raise ValueError("试图接收其他站的任务")
    plan = value["plan"]
    from site_workload import project
    expected_base = project(expected["raw"], owners, site, expected["implementation"])
    if plan["base_digest"] != digest(expected_base) or (expected["rolling"] and
            (not isinstance(plan["batch_id"], str) or not re.fullmatch(r"[a-f0-9]{32}", plan["batch_id"]))):
        raise ValueError("现场账本或初始工作集身份不同")
    changes = plan["changes"]
    if (type(plan["revision"]) is not int or plan["revision"] != len(changes) or
            [r["revision"] for r in changes] != list(range(1, len(changes) + 1)) or
            len({r["id"] for r in changes}) != len(changes) or
            any(not re.fullmatch(r"[a-f0-9]{64}", r["digest"]) for r in changes) or
            plan["head"] != (changes[-1]["head"] if changes else None) or
            type(plan["sealed"]) is not bool):
        raise ValueError("清单修订链不完整")
    ctr = coverage(members)
    if value["complete_stage"]:
        ctr.setdefault(value["complete_stage"], {"total": 0})
    if ctr != value["coverage"]:
        raise ValueError("阶段覆盖计数不符")
    tasks = value["tasks"]
    if {k for k, m in members.items() if m["state"] == "accepted"} != tasks.keys():
        raise ValueError("接受代次与回传任务集合不同")
    programs = value["programs"]
    if set(programs) != {r["release"] for r in tasks.values()}:
        raise ValueError("回传的程序清单和实际接受代次不同")
    for release, manifest in programs.items():
        data = (json.dumps(manifest, separators=(",", ":"), ensure_ascii=False, sort_keys=True, allow_nan=False)
                + "\n").encode()
        if (hashlib.sha256(data).hexdigest() != release or manifest["kind"] != "program" or
                manifest["base"] != expected["baseline"] or manifest["implementation"] != expected["implementation"]):
            raise ValueError("接受代次的程序清单与发布身份不同")
    contracts = {key: contract(base_tasks[key]) for key in original}
    controls = {key: "active" for key in original}
    priorities = {key: base_tasks[key].get("priority", 0) for key in original}
    previous = None
    records = value["records"]
    if len(records) != len(changes):
        raise ValueError("缺少产生该清单的原始修订")
    policies = value["policies"]
    sealed = not expected["rolling"]
    policy_ids = [r["id"] for r in changes if r["id"].startswith("site-policy-")]
    if [f"site-policy-{n}-{digest(step)}" for n, step in enumerate(policies, 1)] != policy_ids:
        raise ValueError("持久现场策略与清单修订不同")
    for change, record in zip(changes, records):
        request = record["changes"]
        if (sealed or record["previous"] != previous or digest(record) != change["head"] or
                digest(request) != change["digest"] or request["id"] != change["id"] or
                request["base"] + 1 != change["revision"]):
            raise ValueError("滚动任务声明与修订链不同")
        sealed = request.get("seal", False)
        previous = change["head"]
        from runqlib.work_aux import registration
        auxiliary = registration(request)
        if auxiliary:
            if (not expected["batch"].startswith("tide-r5-") or auxiliary["id"] in contracts
                    or any(v["argv"] != ["python3","launch_rank.py","--restore-check"]
                           for v in auxiliary["variants"])):
                raise ValueError("无效的隔离试跑登记")
            continue
        for desc in request.get("add", []):
            if desc["id"] in contracts:
                raise ValueError("修订重复追加已有任务 " + desc["id"])
            contracts[desc["id"]] = contract(desc)
            controls[desc["id"]] = "active"
            priorities[desc["id"]] = desc.get("priority", 0)
        priorities.update(request.get("priorities", {}))
        for field, mode in (("defer", "deferred"), ("resume", "active"), ("withdraw", "withdrawn")):
            for name in request.get(field, []):
                if name not in contracts or controls[name] == "withdrawn" and mode != "withdrawn":
                    raise ValueError("无效的任务控制修订 " + name)
                controls[name] = mode
    if sealed != plan["sealed"]:
        raise ValueError("封存标志与实际修订不同")
    if set(members) != set(contracts):
        raise ValueError("快照漏项或存在未声明任务")
    for key, m in members.items():
        c = m["contract"]
        if c != contracts[key] or m["control"] != controls[key] or m["priority"] != priorities[key]:
            raise ValueError("与冻结任务验收合同不同 " + key)
        meta = dict(result_kind=c["kind"], result_fields=c["fields"], result_equals=c["equals"])
        validate_contract(meta)
        if (m["control"] not in ("active", "deferred", "withdrawn") or
                type(m["generation"]) is not int or m["generation"] < 0 or
                type(m["revision"]) is not int or m["revision"] < m["generation"]):
            raise ValueError("无效代次或任务控制状态 " + key)
        if key in tasks:
            row = tasks[key]
            release = programs[row["release"]]
            if (m["generation"] < 1 or row["generation"] != m["generation"] or
                    row["implementation"] != expected["implementation"] or row["result_kind"] != c["kind"] or
                    row["ranks"] != c["variants"].get(row["variant"]) or
                    type(row["program_revision"]) is not int or row["program_revision"] < 1 or
                    (row["program_revision"], row["application_sha256"], row["runq_commit"]) !=
                    (release["revision"], release["application_sha256"], release["runq"]) or
                    accepted_fields(meta, row["fields"]) != row["fields"]):
                raise ValueError("接受代次或结果与冻结合同不同 " + key)
    stage, final = value["complete_stage"], value["final"]
    if (final and not plan["sealed"] or stage and stage not in value["coverage"] or
            any(m["control"] != "withdrawn" and m["state"] != "accepted" for m in members.values()
                if final or stage and (m["contract"]["r4"].get("stage") or "default") == stage)):
        raise ValueError("声明的全站或阶段封存仍有未完成事项")
    return value


def combine(latest, incoming, results):
    """Preserve evidence from older snapshots, while never rolling task or plan state back."""
    old_plan = latest.get("plan", dict(changes=[], revision=-1))
    new_plan = incoming["plan"]
    overlap = min(len(old_plan["changes"]), len(new_plan["changes"]))
    if latest and (old_plan["batch_id"], old_plan["base_digest"]) != (new_plan["batch_id"], new_plan["base_digest"]):
        raise ValueError("同一站名对应两个独立的运行账本")
    if old_plan["changes"][:overlap] != new_plan["changes"][:overlap]:
        raise ValueError("同站修订历史分叉")
    if latest and old_plan["revision"] == new_plan["revision"] and old_plan != new_plan:
        raise ValueError("同一修订有冲突的封存状态")
    before = latest.get("members", {})
    after = incoming["members"]
    old_revision, new_revision = old_plan["revision"], new_plan["revision"]
    if ((old_revision <= new_revision and not before.keys() <= after.keys()) or
            (old_revision >= new_revision and not after.keys() <= before.keys())):
        raise ValueError("累计修订的成员集合倒退")
    members = dict(before)
    for task, m in after.items():
        old = before.get(task)
        if old is None:
            members[task] = m
            continue
        if old["contract"] != m["contract"] or old_revision == new_revision and old["control"] != m["control"]:
            raise ValueError("同一任务合同或控制记录冲突 " + task)
        if old["revision"] == m["revision"] and (old["generation"], old["state"]) != (m["generation"], m["state"]):
            raise ValueError("同一任务修订的接受证据冲突 " + task)
        newer, older = (m, old) if m["revision"] >= old["revision"] else (old, m)
        if (newer["generation"] < older["generation"] or
                older["state"] == "accepted" and newer["state"] != "accepted"):
            raise ValueError("接受状态或代次倒退 " + task)
        latest_control = m if new_revision >= old_revision else old
        members[task] = dict(newer, control=latest_control["control"], priority=latest_control["priority"])
    for task, row in incoming["tasks"].items():
        if task in results and results[task] != row:
            raise ValueError("已导入的接受结果冲突 " + task)
        results[task] = row
    decisions = dict(latest.get("decisions", {}))
    for name, row in incoming["decisions"].items():
        if name in decisions and decisions[name] != row:
            raise ValueError("科研决策回执冲突 " + name)
        decisions[name] = row
    policies = incoming["policies"] if new_revision >= old_revision else latest["policies"]
    programs = dict(latest.get("programs", {}), **incoming["programs"])
    return dict(plan=new_plan if new_revision >= old_revision else old_plan, policies=policies, programs=programs,
                members=members, coverage=coverage(members), decisions=decisions,
                final=latest.get("final", False) or incoming["final"])


def ingest(root, program, inputs, output):
    from runqlib.shared_io import locked

    raw = read(root / "base/workload.json")
    owners = read(root / "base/owners.json")
    expected = dict(batch=raw["id"], baseline=program["base"], implementation=program["implementation"],
                    rolling=bool(raw.get("rolling")), owners=owners, raw=raw)
    base_tasks = {t["id"]: t for t in raw["tasks"]}
    if any(Path(p).resolve() == output.resolve() for p in inputs):
        raise ValueError("回传输入与导入账本需要各自的路径")
    output.parent.mkdir(parents=True, exist_ok=True)
    with locked(output.with_name(output.name + ".lock")):
        existing = load_return(output)
        if existing is None:
            data = dict(schema=IMPORT, batch=raw["id"], baseline=program["base"],
                        implementation=program["implementation"], sites={}, tasks={}, imports={})
        else:
            checked(existing, IMPORT)
            if any(existing[k] != expected[k] for k in ("batch", "baseline", "implementation")):
                raise ValueError("已有导入账本属于另一批次")
            data = {k: v for k, v in existing.items() if k != "sha256"}
        old_size = len(data["tasks"])
        added_files = []
        for path in inputs:
            value = validate(load_return(path), expected, base_tasks)
            source, site = value["sha256"], value["site"]
            if source in data["imports"]:
                continue
            hook(root, root, "validate_return", snapshot=value)
            for other, detail in data["sites"].items():
                if other != site and detail["members"].keys() & value["members"].keys():
                    raise ValueError("不同站点重复登记同一任务")
            data["sites"][site] = combine(data["sites"].get(site, {}), value, data["tasks"])
            data["imports"][source] = dict(site=site, revision=value["plan"]["revision"],
                                           accepted=len(value["tasks"]), coverage=value["coverage"],
                                           complete_stage=value["complete_stage"], final=value["final"])
            added_files.append(source)
        if added_files or existing is None:
            write_return(output, signed(data))
        return dict(file=str(output), new_files=len(added_files), new_tasks=len(data["tasks"])-old_size,
                    tasks=len(data["tasks"]), sites={s: dict(coverage=d["coverage"], final=d["final"])
                                                      for s, d in data["sites"].items()})
