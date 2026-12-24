#!/usr/bin/env python3
"""Read-only, compact R4/R5 research returns. Only the standard library is needed."""

import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile

if __package__ and __package__ != "__main__":
    from .r4_small import load_snapshot, encode
    from .remote_site.r5_groups import definitions, members_for, names_for, with_sampling, group_detail, validate_point, milestone_gate
else:
    from r4_small import load_snapshot, encode

    if hasattr(__loader__, "archive"):
        from r5_groups import definitions, members_for, names_for, with_sampling, group_detail, validate_point, milestone_gate
    else:
        from remote_site.r5_groups import definitions, members_for, names_for, with_sampling, group_detail, validate_point, milestone_gate

FORMAT = "tide.study.compact.v2"
DELTA = "tide.study.delta.v1"


def digest(x):
    return hashlib.sha256(encode(x)).hexdigest()


def pick(row, names):
    return {k: row[k] for k in names.split() if k in row}


def write(path, body):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = encode(dict(body, sha256=digest(body)))
    if path.suffix == ".gz":
        data = gzip.compress(data, compresslevel=6, mtime=0)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        p = Path(f.name)
        try:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
            os.replace(p, path)
        finally:
            p.unlink(missing_ok=True)
    return len(data)


def read(path, schema=FORMAT):
    with open(path, "rb") as f:
        data = f.read()
    value = json.loads(gzip.decompress(data) if data.startswith(b"\x1f\x8b") else data)
    if value.pop("sha256", None) != digest(value) or value["schema"] != schema:
        raise ValueError("小表内容或版本校验失败")
    return value


def group_id(meta):
    return meta.get("cohort") or meta.get("family") or "default"


def count(members, worksets=None):
    index = defaultdict(Counter)
    for k, m in members.items():
        keys = [m["group"] + "/" + m["stage"], "*/" + m["stage"], m["group"] + "/*"]
        if worksets:
            for name in names_for(k, m, worksets):
                keys.extend([name + "/*", name + "/" + group_detail(name, m)])
        for key in keys:
            label = m["control"] if m["control"] != "active" and m["state"] != "accepted" else m["state"]
            index[key][label] += 1
            index[key]["total"] += 1
    return dict(index)


def show(view, group=None):
    if group and group + "/*" not in view:
        raise ValueError("无此组 " + group)
    print("分组/阶段  已接受/登记  运行  已领  待领  阻塞  暂缓  撤项")
    for key, c in sorted(view.items()):
        g, s = key.split("/", 1)
        if group and g != group or not group and "*" not in (g, s):
            continue

        def num(*k):
            return sum(c.get(i, 0) for i in k)

        print(
            f"{key:18} {num('accepted')}/{c['total']}  {num('running')}  {num('claimed', 'handover')}  "
            f"{num('pending', 'opening')}  {num('blocked')}  {num('deferred')}  {num('withdrawn')}"
        )


def gate(body, group, through):
    if not through:
        return
    # Matched controls belong to cohort A and may serve multiple panels.
    # Include exactly the tasks named by the requested comparison.
    ids = members_for(body, group)
    extra = set()
    if group in ("E", "H") and through in ("formal96", "confirmation"):
        extra.update(body["decisions"].get("match-" + group, {}).get("tasks", []))
        if extra - body["members"].keys():
            raise ValueError("正式对照缺少已登记的成员")
    selected = [m for k, m in body["members"].items() if (k in ids or k in extra) and through == m["stage"]]
    if not selected:
        raise ValueError("没有已登记的组或阶段")
    pending = [m for m in selected if m["control"] != "withdrawn" and m["state"] != "accepted"]
    if group in ("mix", "mix-first", "batch", "baseline", "mechanism", "J", "recipe", "receive", "route", "follow") and any(m["control"] == "withdrawn" for m in selected):
        raise ValueError("采样对照有撤项，无法完整配对。可去掉 --through 导出部分结果")
    needed = set()
    if body["batch"].startswith("tide-r5-"):
        dynamic = group in body.get("worksets", {})
        groups = [group] if group else list("ABCDEFGH")
        if through in ("long96", "continue128"):
            for key, rule in body.get("promotions", {}).items():
                if through == "continue128" and not rule["continue128"]:
                    continue
                if not group or group == rule["group"]:
                    needed.add(key)
        for g in groups:
            if dynamic or g not in set("ABCDEFGH"):
                continue
            if through == "tune24":
                needed.add("tune-" + g)
            if through in ("long96", "continue128"):
                needed.update(("panel-" + g, "wild-" + g))
            if through in ("formal96", "confirmation"):
                needed.add(("match-" if g in ("E", "H") else "panel-") + g)
                # A controls can also be added by E/H matching decisions.
                if g == "A":
                    needed.update(("match-E", "match-H"))
    elif body.get("complete_stage") != through and not body.get("final"):
        raise ValueError("R4 严格带回请先用 snapshot --stage 取得此阶段的完整回执")
    missing = needed - set(body["decisions"])
    if pending or missing:
        raise ValueError(f"{through} 尚有 {len(pending)} 项未接受，等待裁决 {sorted(missing)}")


def compact(snapshot, group=None, through=None, only=False, at_mi=None):
    if snapshot.get("schema") != "tide.site.snapshot.v1":
        raise ValueError("需要经过校验的累计快照")
    plan = snapshot["plan"]
    changes = plan["changes"]
    if len(changes) != plan["revision"] or len(changes) != len(snapshot["records"]):
        raise ValueError("清单修订不完整")
    previous = None
    for i, (change, record) in enumerate(zip(changes, snapshot["records"]), 1):
        if (
            record["previous"] != previous
            or change["revision"] != i
            or digest(record) != change["head"]
            or digest(record["changes"]) != change["digest"]
            or record["changes"]["id"] != change["id"]
        ):
            raise ValueError("清单修订摘要不符")
        previous = change["head"]
    if previous != plan["head"]:
        raise ValueError("清单头不符")
    policy_ids = [r["id"] for r in changes if r["id"].startswith("site-policy-")]
    if policy_ids != [f"site-policy-{n}-{digest(step)}" for n, step in enumerate(snapshot["policies"], 1)]:
        raise ValueError("现场策略与修订链不符")
    if hasattr(__loader__, "archive"):
        from r5_sources import BATCH, can_restore, checked_source
    else:
        if not __package__:
            sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from pilotlab.r5_sources import BATCH, can_restore, checked_source
    sources = {}
    for identity, manifest in snapshot["programs"].items():
        if (
            hashlib.sha256(encode(manifest) + b"\n").hexdigest() != identity
            or manifest["base"] != snapshot["baseline"]
            or manifest["implementation"] != snapshot["implementation"]
        ):
            raise ValueError("程序与本批身份不同")
        if snapshot["batch"] == BATCH:
            sources[identity] = checked_source(manifest)
    out = pick(snapshot, "batch baseline site implementation sampled_at final complete_stage")
    out.update(
        schema=FORMAT,
        plan=pick(snapshot["plan"], "revision head sealed base_digest batch_id"),
        lineage=[r["head"] for r in snapshot["plan"]["changes"]],
        policies=[digest(p) for p in snapshot["policies"]],
        decisions={},
        members={},
        tasks={},
        models={},
        programs={},
        gate=dict(group=group, through=through),
    )
    sets, promotions = definitions(snapshot["policies"])
    if snapshot.get("scheduling"):
        out["scheduling"] = snapshot["scheduling"]
    out["worksets"] = with_sampling(sets, (m["contract"]["r4"]["case"] for m in snapshot["members"].values()),
                                     snapshot.get("panels", ()), snapshot.get("scheduling", {}).get("long", ()))
    out["promotions"] = {k: pick(v, "group criterion top continue128") for k, v in promotions.items()}
    for k, m in snapshot["members"].items():
        meta = m["contract"]["r4"]
        c = meta["case"]
        if c["id"] != k:
            raise ValueError("任务与配方不符 " + k)
        member = pick(
            m, "state control revision generation priority error provisional_curve capacity_failures capacity_retry milestones schedule eligible_since"
        )
        reason = m.get("reason", "")
        if reason and len(reason) <= 64 and reason.replace("_", "").isalnum():
            member["reason"] = reason
        member.update(
            group=group_id(meta),
            stage=meta["stage"],
            line=meta.get("line"),
            family=meta.get("family"),
            case=c,
        )
        for point in member.get("milestones", []):
            validate_point(point, c, member["generation"])
        out["members"][k] = member
        if (m["state"] == "accepted") != (k in snapshot["tasks"]):
            raise ValueError("验收范围不符 " + k)
    for k, r in snapshot["tasks"].items():
        m = out["members"][k]
        c = m["case"]
        f = r["fields"]
        ev = f["evaluation"]
        a = f["activity"]
        w = f["work"]
        u = f["resources"]
        if u.get("execution_profile") and c.get("parent_task"):
            parent = snapshot["tasks"][c["parent_task"]]["fields"]["resources"]["execution_segments"]
            if u["execution_segments"][: len(parent)] != parent:
                raise ValueError("接续任务的执行历史与父任务不符 " + k)
        if (
            r["generation"] != m["generation"]
            or f["plan_sha256"] != digest(c)
            or f["model_id"] != c["model_id"]
            or ("sampling_arm" in c and (
                u.get("training_stream") != c["training_stream"]
                or w.get("document_batches", {}).get("tokens") != c["target_tokens"]
                or w["document_batches"].get("updates") != f["optimizer_steps"]
            ))
            or ev["split"] != c["evaluation_split"]
            or f["tokens"] != c["target_tokens"]
            or not a["qualified"]
            or ev["tokens"] != c["evaluation_tokens"]
            or not math.isfinite(ev["nll"])
            or not math.isclose(ev["nll"] * ev["tokens"], ev["nll_sum"], rel_tol=1e-10)
        ):
            raise ValueError("结果与冻结配方不符 " + k)
        model = c["model_id"]
        traffic = w.get("tide_edge_traffic") or {}
        frozen = dict(
            model_sha256=u["model_sha256"],
            family=f["family"],
            graph=traffic.get("graph"),
            p=a["backbone_parameters"],
            full=a["whole_model_parameters"],
        )
        if out["models"].setdefault(model, frozen) != frozen:
            raise ValueError("同名模型出现不同结构 " + model)
        manifest = snapshot["programs"][r["release"]]
        if (
            r["implementation"] != snapshot["implementation"]
            or r["program_revision"] != manifest["revision"]
            or r["application_sha256"] != manifest["application_sha256"]
            or r["runq_commit"] != manifest["runq"]
        ):
            raise ValueError("训练程序来源不符 " + k)
        if snapshot["batch"] == BATCH:
            expected = sources[r["release"]]
            prior = u.get("restored_model_source_sha256")
            if (u.get("model_source_sha256") != expected
                    or (prior is not None and not can_restore(prior, expected))):
                raise ValueError("模型或恢复源码未经本批核验 " + k)
        code = str(r["program_revision"])
        program = pick(r, "runq_commit application_sha256 release")
        if out["programs"].setdefault(code, program) != program:
            raise ValueError("同一程序版本出现不同内容")
        row = pick(
            r,
            "generation ranks variant program_revision wall_seconds previous_attempt_seconds previous_attempt_time_missing previous_accepted_training_seconds",
        )
        row.update(pick(f, "dataset_id optimizer_steps segment_steps tokens"))
        row["training_curve"] = [[v["end_token"], v["tokens"], v["mean"]] for v in r.get("nll") or []]
        row["metrics_partial"] = r.get("partial", False)
        row.update(
            evaluation=pick(ev, "nll nll_sum split tokens coverage_sha256"),
            groups=[[g["group"], g["tokens"], g["nll_sum"]] for g in ev["groups"]],
            activity=pick(a, "active_backbone_parameters active_ratio measured_tokens by_category"),
            work=pick(
                w,
                "document_batches quality_curve gradients interventions physical_forward_counts router_counts sampled_input_slots empty_output_positions",
            ),
            traffic=traffic.get("by_layer_and_distance"),
            usage=pick(
                u,
                "training_stream model_source_sha256 restored_model_source_sha256 world backend precision train_seconds chip_seconds train_nll_sum microbatch_rows_per_rank torch_version execution_profile evaluation_rows execution_segments row_trials",
            ),
            ranks_work=[
                dict(
                    hbm=v["hbm"],
                    eval_s=v["eval_seconds"],
                    **pick(
                        v.get("train_work", {}),
                        "checkpoint_seconds successful_checkpoint_calls checkpoint_blob_bytes curve_seconds input_seconds forward_loss_seconds backward_seconds gradient_sync_seconds sampled_steps range_retries eval_oom_retries eval_backoffs",
                    ),
                )
                for v in u["ranks"]
            ],
        )
        out["tasks"][k] = row
    for v in snapshot["decisions"].values():
        selected = pick(v, "key kind stage status members tasks details")
        selected["evidence"] = sorted(v["evidence"])
        if set(selected["evidence"]) - out["tasks"].keys():
            raise ValueError("裁决缺少依据")
        out["decisions"][v["key"]] = selected
    if group and not members_for(out, group):
        raise ValueError("无此组 " + group)
    gate(out, group, through)
    if at_mi is not None:
        if through:
            raise ValueError("里程碑和完整阶段请分别检查")
        milestone_gate(out, group, at_mi)
        out["gate"]["at_mi"] = at_mi
    return subset(out, group) if only else out


def subset(body, group):
    """Subset only after validating the full evidence and any requested gate."""
    if not group:
        raise ValueError("仅导出一组需要 --group")
    ids = members_for(body, group)
    if not ids:
        raise ValueError("未知组或组内当前没有任务 " + group)
    members = {k: m for k, m in body["members"].items() if k in ids}
    tasks = {k: t for k, t in body["tasks"].items() if k in ids}
    models = {members[k]["case"]["model_id"] for k in tasks}
    programs = {str(t["program_revision"]) for t in tasks.values()}
    # A decision is meaningful only with every referenced input and output.
    decisions = {
        k: r
        for k, r in body["decisions"].items()
        if r["evidence"] and set(r["evidence"]) | set(r["tasks"]) <= ids
    }
    selected = dict(
        body,
        partial=True,
        final=False,
        complete_stage=None,
        slices=[
            dict(
                group=group,
                through=body["gate"]["through"],
                revision=body["plan"]["revision"],
                sampled_at=body["sampled_at"],
                members=len(ids),
                rules=body.get("worksets", {}).get(group),
            )
        ],
        members=members,
        tasks=tasks,
        decisions=decisions,
        models={k: v for k, v in body["models"].items() if k in models},
        programs={k: v for k, v in body["programs"].items() if k in programs},
        promotions={k: v for k, v in body.get("promotions", {}).items() if v["group"] == group},
        worksets={k: v for k, v in body.get("worksets", {}).items() if k == group},
    )
    selected.pop("scheduling", None)
    if "at_mi" in body["gate"]:
        selected["slices"][0]["at_mi"] = body["gate"]["at_mi"]
    return selected


def merge_slices(a, b):
    # Workload lineage governs policy order. Each task also has an independent revision.
    for field in ("lineage", "policies"):
        left, right = a[field], b[field]
        n = min(len(left), len(right))
        if left[:n] != right[:n]:
            raise ValueError("分组小表来自不同的修订链")
    order = lambda v: (v["plan"]["revision"], v["sampled_at"])
    old, new = sorted((a, b), key=order)
    if old["plan"]["revision"] == new["plan"]["revision"] and old["plan"] != new["plan"]:
        raise ValueError("同修订的账本身份不同")
    out = dict(new)
    for key in ("tasks", "decisions", "models", "programs"):
        for k, r in old[key].items():
            if k in new[key] and new[key][k] != r:
                raise ValueError("组间已有结果冲突 " + k)
        out[key] = {**old[key], **new[key]}
    members = dict(old["members"])
    # A previous merge can contain controls collected at several plan revisions.
    # Task revisions only describe execution and do not order scheduling changes.
    controls = {k: old.get("control_revisions", {}).get(k, old["plan"]["revision"]) for k in members}
    for k, m in new["members"].items():
        revision = new.get("control_revisions", {}).get(k, new["plan"]["revision"])
        prior = members.get(k)
        if prior:
            if any(prior.get(f) != m.get(f) for f in ("case", "group", "stage", "line", "family")):
                raise ValueError("分组成员定义冲突 " + k)
            if controls[k] == revision and any(prior.get(f) != m.get(f) for f in ("priority", "control")):
                raise ValueError("同一清单的控制状态不同 " + k)
            if prior["revision"] == m["revision"] and any(prior[f] != m[f] for f in ("generation", "state")):
                raise ValueError("任务同修订冲突 " + k)
            newest, earlier = (prior, m) if prior["revision"] > m["revision"] else (m, prior)
            if (
                newest["generation"] < earlier["generation"]
                or earlier["state"] == "accepted"
                and newest["state"] != "accepted"
            ):
                raise ValueError("任务进度倒退 " + k)
            control = prior if controls[k] > revision else m
            m = dict(newest, control=control["control"], priority=control.get("priority"))
        controls[k] = max(controls.get(k, 0), revision)
        members[k] = m
    if {k for k, m in members.items() if m["state"] == "accepted"} != set(out["tasks"]):
        raise ValueError("成员与结果不一致")
    # A full, at least as recent source supersedes partial evidence only if it covers it.
    for source in (new, old):
        if (
            not source.get("partial")
            and source["plan"] == new["plan"]
            and all(source[k] == out[k] for k in ("tasks", "decisions", "models", "programs"))
            and source["members"] == members
        ):
            return source
    if old["final"] or new["final"]:
        raise ValueError("合并超出封存范围")
    out.update(
        members=members,
        partial=True,
        final=False,
        complete_stage=None,
        gate=dict(group=None, through=None),
        control_revisions={k: r for k, r in controls.items() if r != new["plan"]["revision"]},
    )
    out.pop("scheduling", None)
    out["slices"] = list({digest(x): x for v in (old, new) for x in v.get("slices", [])}.values())
    if old["plan"] == new["plan"]:
        for key in ("worksets", "promotions"):
            for name, rule in old.get(key, {}).items():
                if name != "long" and name in new.get(key, {}) and new[key][name] != rule:
                    raise ValueError("同一修订组定义冲突")
            out[key] = {**old.get(key, {}), **new.get(key, {})}
    return out


def combine(old, new):
    if not old:
        return new
    if any(old[k] != new[k] for k in ("batch", "baseline", "site", "implementation")):
        raise ValueError("不同批次、基线或站点")
    if any(old["plan"].get(k) != new["plan"].get(k) for k in ("base_digest", "batch_id")):
        raise ValueError("同一站点对应不同账本")
    for k in old["members"].keys() & new["members"].keys():
        previous = {a["g"]: a for a in old["members"][k].get("schedule", ())}
        for attempt in new["members"][k].get("schedule", ()):
            base = previous.get(attempt["g"], {})
            for field in ("claimed","session","variant","restore","restore_g","started","ended","priority",
                          "program","program_runq","worker_program","executor","capacity_basis","chip_capacity_mib"):
                if field in base and field in attempt and base[field] != attempt[field]:
                    raise ValueError("已记录的调度代次冲突 " + k)
        prior = {p["at"]: p for p in old["members"][k].get("milestones", [])}
        for p in new["members"][k].get("milestones", []):
            if p["at"] in prior and prior[p["at"]] != p:
                raise ValueError("已确认的里程碑冲突 " + k)
    if old.get("partial") or new.get("partial"):
        return merge_slices(old, new)
    for k in ("lineage", "policies"):
        if new[k][: len(old[k])] != old[k]:
            raise ValueError("清单分叉或倒退")
    for k in ("tasks", "models", "decisions", "programs"):
        if any(new[k].get(i) != v for i, v in old[k].items()):
            raise ValueError("已有记录缺失或冲突 " + k)
    if old["final"] and not new["final"] or new["plan"]["revision"] < old["plan"]["revision"]:
        raise ValueError("封存或清单修订倒退")
    for k, before in old["members"].items():
        after = new["members"].get(k)
        if (
            not after
            or after["case"] != before["case"]
            or after["revision"] < before["revision"]
            or after["generation"] < before["generation"]
            or before["revision"] == after["revision"] and before["state"] != after["state"]
            or {a["g"] for a in before.get("schedule", ())} - {a["g"] for a in after.get("schedule", ())}
        ):
            raise ValueError("成员缺失、训练定义不同或代次倒退 " + k)
    return new


def changes(old, new):
    """Keep the original field names. Replace changed arrays unless only their tail grew."""
    patch = {}
    for k in old.keys() - new.keys():
        patch[k] = ["delete"]
    for k, value in new.items():
        prior = old.get(k)
        if k not in old:
            patch[k] = ["set", value]
        elif isinstance(prior, dict) and isinstance(value, dict):
            part = changes(prior, value)
            if part:
                patch[k] = ["edit", part]
        elif encode(prior) != encode(value):
            if (isinstance(prior, list) and isinstance(value, list) and prior and len(value) > len(prior)
                    and encode(prior) == encode(value[:len(prior)])):
                patch[k] = ["append", value[len(prior):]]
            else:
                patch[k] = ["set", value]
    return patch


def patched(old, patch):
    if not isinstance(old, dict) or not isinstance(patch, dict):
        raise ValueError("差异对象格式错误")
    out = old.copy()
    for k, edit in patch.items():
        if not isinstance(edit, list):
            raise ValueError("差异记录格式错误")
        if edit == ["delete"] and k in old:
            del out[k]
        elif len(edit) == 2 and edit[0] == "set":
            out[k] = edit[1]
        elif len(edit) == 2 and edit[0] == "edit":
            out[k] = patched(old[k], edit[1])
        elif (len(edit) == 2 and edit[0] == "append" and isinstance(old.get(k), list)
              and isinstance(edit[1], list)):
            out[k] = old[k] + edit[1]
        else:
            raise ValueError("未知差异操作 " + k)
    return out


def successor(old, new):
    if (old.get("partial") or new.get("partial") or old["schema"] != FORMAT or new["schema"] != FORMAT
            or new["sampled_at"] < old["sampled_at"]):
        raise ValueError("增量只接受按时间先后排列的全站小表")
    return combine(old, new)


def difference(old, new):
    successor(old, new)
    return dict(schema=DELTA, batch=new["batch"], previous=digest(old), target=digest(new),
                changes=changes(old, new))


def restore(old, delta):
    if delta["schema"] != DELTA or delta["batch"] != old["batch"] or delta["previous"] != digest(old):
        raise ValueError("差异所需的上次全站小表不匹配")
    new = patched(old, delta["changes"])
    if digest(new) != delta["target"]:
        raise ValueError("合并后的全表摘要不同")
    return successor(old, new)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("export", "import", "show", "diff", "merge"))
    p.add_argument("source", nargs="?", type=Path)
    p.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    p.add_argument("--output", type=Path)
    p.add_argument("--previous", type=Path, help="上次全站小表")
    p.add_argument("--delta", type=Path, help="全站导出时另外生成差异文件")
    p.add_argument("--through")
    p.add_argument("--at-mi", type=int)
    p.add_argument("--group")
    p.add_argument("--only", action="store_true", help="只保留指定组，单独导入或合并多组")
    a = p.parse_args()
    if a.only and (a.action != "export" or not a.group):
        p.error("--only 需要 export --group 组名")
    if a.action != "show" and not a.output:
        p.error("需要 --output")
    if a.action != "export" and not a.source:
        p.error("请提供小表")
    if a.source and a.output and a.source.resolve() == a.output.resolve():
        p.error("请保留原件")
    if a.previous or a.delta or a.action in ("diff", "merge"):
        if (not a.previous or a.only or a.action not in ("export", "diff", "merge")
                or bool(a.delta) != (a.action == "export")):
            p.error("增量导出同时提供 --previous 和 --delta。diff 或 merge 用 --previous 和 --output")
        if any(path and (path.exists() or path.is_symlink()) for path in (a.output, a.delta)) or (
                a.delta and a.output.resolve() == a.delta.resolve()):
            p.error("增量操作请用不同的新输出文件名，保留原件")
        previous = read(a.previous)
        if previous.get("partial"):
            p.error("增量需要上次全站小表")
    if a.action == "export":
        with tempfile.TemporaryDirectory() as tmp:
            src = a.source or Path(tmp) / "source.json.gz"
            if not a.source:
                cmd = [sys.executable, str(a.root / "job.py"), "snapshot", "--output", str(src)]
                if a.through and not a.group:
                    cmd += ["--stage", a.through]
                result = subprocess.run(cmd, stdout=subprocess.DEVNULL)
                if result.returncode:
                    raise SystemExit(result.returncode)
            raw, _, _ = load_snapshot(src)
            data = compact(raw, a.group, a.through, a.only, a.at_mi)
    elif a.action == "merge":
        data = restore(previous, read(a.source, DELTA))
    else:
        data = read(a.source)
        if a.action == "import" and a.output.exists():
            data = combine(read(a.output), data)
    if a.delta or a.action == "diff":
        delta = difference(previous, data)
        target = a.delta or a.output
        size = write(target, delta)
        restore(previous, read(target, DELTA))
        print(f"带回差异 {target}  {size} bytes  旧表 {delta['previous'][:12]} → 新表 {delta['target'][:12]}")
    if a.action not in ("show", "diff"):
        size = write(a.output, data)
        if read(a.output) != data:
            raise ValueError("写入后校验失败")
        print(f"{a.output}  {size} bytes")
    print(
        f"{data['batch']}  清单 r{data['plan']['revision']}  已接受 {len(data['tasks'])}/{len(data['members'])}  封存 {data['final']}"
    )
    if data.get("partial"):
        print("分组小表，仅含选中成员。合并后的状态可来自不同时间，发布策略请另用全站累计小表。")
    show(count(data["members"], data.get("worksets")), a.group)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, KeyError, OSError) as exc:
        sys.exit(f"RETURN {exc}")
