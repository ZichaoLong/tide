#!/usr/bin/env python3
"""离线审阅 R4 的研究计划与阶段快照或累计导入账本。仅依赖 Python 标准库。"""
import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import sys
import tempfile


SNAPSHOT = "tide.site.snapshot.v1"
IMPORT = "tide.site.import.v1"
STRICT = ("tide", "dense_P", "dense_A", "moe_joint")
BEST = ("tide", "transformer", "moe")
BOOTSTRAP_DRAWS = 2048
# This file also travels alone to an offline analysis machine. The packaged
# checkpoint reader imports the very same pair for one-way migration.
FIELD_BATCH = "tide-r4-f0589ec0de92"
FIELD_BASE = "c5b22f537bc1c55ae45beac53015747b8a59557c36ef283a3afca9a219dbfb18"
FIELD_IMPLEMENTATION = "8c3cd13edab52f77e1229a6487d03d83942ce67db91ed25b6ff4f66895706e17"
LEGACY_SOURCE = "2b98e1995f61467c14a09d0d086720be5be8147eeb4a373408f97f8775f27fc0"
TILED_SOURCE = "7d83fd09fc0118ea3e89df4101c4f1234e0f29392a9ac7f12298577fb71ee2d4"


def digest(value):
    body = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(body.encode()).hexdigest()


def load(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as f:
        return json.load(f)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(value):
    return isinstance(value, str) and re.fullmatch(r"[a-f0-9]{64}", value)


def number(x):
    return type(x) in (float, int) and math.isfinite(x)


def close(a, b):
    return number(a) and number(b) and math.isclose(a, b, rel_tol=1e-8, abs_tol=1e-10)


def program_source(manifest):
    """Reconstruct r4_train.model_source from a release without importing Torch."""
    return digest({name[4:]: entry["sha256"] for name, entry in manifest["files"].items()
                   if name in ("app/pilotlab/models.py", "app/pilotlab/models3.py")
                   or (name.startswith("app/tide/") and name.endswith(".py"))})


def verify_sources(packet, sites, owners):
    if packet["batch"] != FIELD_BATCH:
        require(len({r["fields"]["resources"]["model_source_sha256"] for r in packet["tasks"].values()}) <= 1,
                "同一冻结批次出现不同的模型实现摘要")
        return
    require((packet["baseline"], packet["implementation"]) == (FIELD_BASE, FIELD_IMPLEMENTATION),
            "R4 底包或科研合同与批准的模型实现不符")
    checked = {}
    for task, row in packet["tasks"].items():
        key = owners[task], row.get("release")
        if key not in checked:
            manifest = sites[key[0]].get("programs", {}).get(key[1])
            require(manifest and manifest["batch"] == FIELD_BATCH and manifest["base"] == FIELD_BASE
                    and manifest["implementation"] == FIELD_IMPLEMENTATION and manifest["kind"] == "program",
                    f"{task} 缺少本批的程序清单")
            data = json.dumps(manifest, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
            require(hashlib.sha256((data + "\n").encode()).hexdigest() == key[1], f"{task} 程序清单摘要不符")
            revision = manifest["revision"]
            source = program_source(manifest)
            require(type(revision) is int and revision >= 1 and
                    source == (LEGACY_SOURCE if revision < 8 else TILED_SOURCE), f"{task} 未批准的模型实现")
            checked[key] = (revision, source, manifest["application_sha256"], manifest["runq"])
        usage = row["fields"]["resources"]
        require((row.get("program_revision"), usage["model_source_sha256"], row.get("application_sha256"),
                 row.get("runq_commit")) == checked[key], f"{task} 训练回执与程序清单不符")
        restored = usage.get("restored_model_source_sha256")
        require(restored is None or restored == usage["model_source_sha256"] or
                (restored, usage["model_source_sha256"]) == (LEGACY_SOURCE, TILED_SOURCE),
                f"{task} 检查点来源不符")


def receipt_rows(plan, packet):
    require(plan["schema"] == "tide.r4.research.v1", "需要冻结的 R4 research.json")
    signature = digest({k: v for k, v in plan.items() if k != "batch"})
    require(plan["batch"] == "tide-r4-" + signature[:12], "冻结研究计划的批次摘要不同")
    formal, development = plan["formal_seeds"], plan["dev_seeds"]
    require(len(formal) == len(set(formal)) == 3 and len(development) == len(set(development)) == 2 and
            len(set(formal + development + [plan["exploration_seed"]])) == 6, "预注册的探索、开发和三枚正式种子需要独立")
    require(packet["schema"] in (SNAPSHOT, IMPORT), "需要 job.py snapshot 或 import 的输出")
    require(packet["sha256"] == digest({k: v for k, v in packet.items() if k != "sha256"}), "回执摘要不同")
    require(packet["batch"] == plan["batch"], "回执与研究计划的批次不同")
    sites = {packet["site"]: packet} if packet["schema"] == SNAPSHOT else packet["sites"]
    members, decisions, owners, policy_tasks = {}, {}, {}, {}
    for site, detail in sorted(sites.items()):
        require(not members.keys() & detail["members"].keys(), "不同站点重复登记同一任务")
        for task, m in detail["members"].items():
            require(m["control"] in ("active", "deferred", "withdrawn"), f"{task} 任务控制状态无效")
            members[task] = m
            owners[task] = site
        for revision, step in enumerate(detail.get("policies", []), 1):
            for added in step.get("add", []):
                require(added["id"] in detail["members"], "现场策略追加了未登记的任务")
                policy_tasks[added["id"]] = dict(site=site, policy_step=revision, task=added["id"])
        for filename, d in detail["decisions"].items():
            require(d["schema"] == "tide.r4.decision.v1" and filename == d["key"] + ".json", "科研裁决标识不同")
            require(d["key"] not in decisions or d == decisions[d["key"]], "不同站点科研裁决冲突")
            decisions[d["key"]] = d
    require({k for k, m in members.items() if m["state"] == "accepted"} == packet["tasks"].keys(),
            "已接受的任务集合与快照成员不同")
    rows = {}
    for task, raw in packet["tasks"].items():
        m = members[task]
        r4 = m["contract"]["r4"]
        rows[task] = validate_row(plan, task, r4, raw, m, packet["implementation"])
        rows[task]["site"] = owners[task]
    verify_sources(packet, sites, owners)
    for task, row in rows.items():
        c, f = row["case"], row["fields"]
        parent_id = c.get("parent_task")
        if parent_id:
            external = f["parent"]
            require(external.get("kind") == "parent" and external["task"] == parent_id and sha(external["manifest_sha256"]),
                    f"{task} 父任务引用不符")
            if parent_id not in rows:
                row["missing_ancestry"] = [parent_id]
                continue
            parent = rows[parent_id]["fields"]
            require(all(external[k] == parent["checkpoint"][k] for k in ("generation", "step", "manifest_sha256"))
                    and c["start_tokens"] == parent["tokens"]
                    and f["optimizer_steps"] - f["segment_steps"] == parent["optimizer_steps"]
                    and all(parent[k] == f[k] for k in ("model_id", "seed", "dataset_id")),
                    f"{task} 父检查点内容、代次或训练边界不同")
        else:
            require(c["start_tokens"] == 0 and f["parent"].get("kind") == "fresh" and
                    f["segment_steps"] == f["optimizer_steps"], f"{task} 初始轨迹包含未注明的前缀")
    # A returned endpoint may itself have a known parent but a missing grandparent.
    for task, row in rows.items():
        visited = set()
        current = task
        while current in rows:
            require(current not in visited, f"{task} 检查点轨迹成环")
            visited.add(current)
            current = rows[current]["case"].get("parent_task")
        row["missing_ancestry"] = [current] if current else []
        row["policy_additions"] = [policy_tasks[k] for k in sorted(visited & policy_tasks.keys())]
    return sites, members, rows, decisions, signature


def validate_row(plan, task, r4, raw, member, implementation):
    c, f = r4["case"], raw["fields"]
    variant = raw["variant"]
    require(raw["generation"] == member["generation"] and type(raw["generation"]) is int and raw["generation"] > 0
            and raw["implementation"] == implementation and raw["ranks"] == member["contract"]["variants"].get(variant),
            f"{task} 接受代次、实现或 rank 数不符")
    stage, model = r4["stage"], c["model_id"]
    required_id = stage + "-" + digest([plan["batch"], stage, {k: v for k, v in c.items() if k != "id"}])[:22]
    require(task == c["id"] == required_id and digest(c) == f["plan_sha256"], f"{task} 任务或配方摘要不同")
    split = "confirmation" if stage == "confirmation" else "selection"
    expected_eval = plan["confirmation_tokens"] if split == "confirmation" else plan["eval_tokens"]
    if stage in ("probe", "restore"):
        expected_eval = min(expected_eval, 512)
    require((stage not in plan["stages"] or c["target_tokens"] == plan["stages"][stage])
            and c["evaluation_tokens"] == expected_eval and c["evaluation_split"] == split
            and c["precision"] == plan.get("precision", "fp32")
            and c["mode"] == ("eval" if split == "confirmation" else "train"), f"{task} 阶段预算、评估样本数或配方不同")
    require(model in plan["rows"] and r4["model_id"] == f["model_id"] == model
            and f["family"] == r4["family"] == plan["rows"][model]["family"]
            and f["seed"] == c["seed"] and f["tokens"] == c["target_tokens"] and f["corpus"] == c["corpus"]
            and f["dataset_id"] == plan["datasets"][c["corpus"]]
            and c["data_seed"] == plan["data_seed"] and c["sequence_length"] == plan["sequence_length"]
            and r4["line"] == ("formal" if c["seed"] in plan["formal_seeds"] else "development"),
            f"{task} 模型、数据集、种子或有效 token 数不符")
    expected_steps = (c["target_tokens"] - c["start_tokens"] + c["update_tokens"] - 1) // c["update_tokens"]
    cp, res = f["checkpoint"], f["resources"]
    require(f["segment_steps"] == expected_steps and f["optimizer_steps"] == f["steps"] == cp["step"]
            and cp["generation"] == raw["generation"] and sha(cp["manifest_sha256"])
            and res["update_tokens"] == c["update_tokens"] and res["world"] == raw["ranks"]
            and res["effective_train_tokens"] == f["tokens"] and res["precision"] == c["precision"],
            f"{task} 优化器步、检查点、精度或资源记录不符")
    require(sha(res["model_source_sha256"]) and sha(res["model_sha256"])
            and res["model_sha256"] == plan["rows"][model]["model_sha256"]
            and res["training_stream"] == "document-order-v1" and res["data_seed"] == c["data_seed"]
            and res["sequence_length"] == c["sequence_length"] and len(res["ranks"]) == raw["ranks"],
            f"{task} 实际加载的模型摘要、数据顺序或 rank 记录不同")
    e, a = f["evaluation"], f["activity"]
    require(e["status"] == "completed" and e["tokens"] == c["evaluation_tokens"] > 0
            and e["split"] == c["evaluation_split"] and sha(e["coverage_sha256"])
            and e["document_groups"] == "frozen_split_document_index_mod_16"
            and e["unit"] == "natural_log_per_supervised_next_token", f"{task} 评估集合或单位不符")
    if stage == "confirmation" or e["split"] == "confirmation":
        require(stage == "confirmation" and e["split"] == "confirmation" and c["parent_task"]
                and c["target_tokens"] == c["start_tokens"] and f["segment_steps"] == 0,
                f"{task} 确认集只能评估已冻结的父检查点")
    groups = e["groups"]
    require([g["group"] for g in groups] == list(range(16))
            and all(type(g["tokens"]) is int and g["tokens"] >= 0 and number(g["nll_sum"]) and g["nll_sum"] >= 0
                    and (g["tokens"] or g["nll_sum"] == 0) for g in groups)
            and sum(g["tokens"] for g in groups) == e["tokens"] and close(sum(g["nll_sum"] for g in groups), e["nll_sum"])
            and close(e["nll_sum"]/e["tokens"], e["nll"]), f"{task} 文档分组、有效 token 或 NLL 和不符")
    require(a["qualified"] is True and a["backbone_parameters"] == plan["rows"][model]["backbone"] > 0 and a["measured_tokens"] ==
            min(c["activity_tokens"], e["tokens"]) and 0 <= a["active_backbone_parameters"] <= a["backbone_parameters"]
            and close(a["active_ratio"], a["active_backbone_parameters"]/a["backbone_parameters"]),
            f"{task} 活动测量未通过")
    return dict(task=task, stage=stage, line=r4["line"], case=c, fields=f, raw=raw, control=member["control"])


def coverage(row):
    f = row["fields"]
    e, c = f["evaluation"], row["case"]
    return (f["dataset_id"], e["split"], c["eval_seed"], c["sequence_length"], e["coverage_sha256"],
            e["tokens"], tuple(g["tokens"] for g in e["groups"]))


def usable(row):
    return row and row["control"] != "withdrawn" and not row["missing_ancestry"] and not row["policy_additions"]


def selection_status(plan, decision, rows):
    issues = []
    stage = {"strict_pair": "exploration24", "scale": "exploration24", "tuning": "tune4", "budget_best": "tune24"}[decision["kind"]]
    seeds = set(plan["dev_seeds"]) if decision["kind"] in ("tuning", "budget_best") else {plan["exploration_seed"]}
    for key, evidence in decision["evidence"].items():
        row = rows.get(key)
        if not usable(row):
            issues.append("缺少可用选择回执 " + key)
        if row is None:
            continue
        f, e = row["fields"], row["fields"]["evaluation"]
        a = f["activity"]
        require(e["split"] == "selection" and evidence["seed"] in seeds and row["stage"] == stage and row["line"] == "development"
                and evidence["task"] == key and evidence["generation"] == row["raw"]["generation"]
                and evidence["model"] == f["model_id"] and evidence["seed"] == f["seed"]
                and close(evidence["lr"], row["case"]["lr"]) and close(evidence["nll"], e["nll"])
                and evidence["coverage"] == e["coverage_sha256"] and close(evidence["p"], a["backbone_parameters"])
                and close(evidence["a"], a["active_backbone_parameters"]) and close(evidence["ratio"], a["active_ratio"]),
                f"{decision['key']} 与所引选择回执 {key} 的数值不同")
    return issues


def audit_primary(plan, decision, exploration, rows):
    """Reproduce the frozen development choice using every declared eligible model."""
    design, key = plan["design"], decision["key"]
    pool = (design["development_pools"][int(key.split("-")[-1])-1] if key.startswith("development-")
            else design["fixed_groups"][key])
    members = {m["role"]: m["model"] for m in decision["members"]}
    limits = plan["matching"]
    issues = []

    def available(models, role):
        found, unknown = [], []
        for model in models:
            pair = exploration.get(model)
            if pair and pair[1]["control"] == "withdrawn":
                continue
            row = rows.get(pair[0]) if pair else None
            if not usable(row):
                unknown.append(model)
            else:
                found.append(row)
        if unknown:
            issues.append(f"{role} 有 {len(unknown)} 个冻结候选尚缺选择证据")
        return found

    primaries = available(pool, "tide")
    if not primaries:
        return issues
    expected = min(primaries, key=lambda r: (r["fields"]["evaluation"]["nll"], r["case"]["model_id"]))
    if members.get("tide") != expected["case"]["model_id"]:
        issues.append("Tide 与冻结候选池的开发集最优项不同")
        return issues
    primary = expected["fields"]["activity"]
    for role, coords in (("dense_P", ("p",)), ("dense_A", ("a",)), ("moe_joint", ("p", "a", "ratio"))):
        family = "moe" if role == "moe_joint" else "transformer"
        size = primary["active_backbone_parameters"] if role == "dense_A" else primary["backbone_parameters"]
        if size <= 0:
            issues.append(role + " 无正值匹配基准")
            continue
        models = [m for m, spec in plan["rows"].items() if spec["family"] == family and not spec.get("legacy_top1")
                  and abs(spec["backbone"]/size-1) <= limits["parameter_relative"] + 1e-10]
        candidates = []
        for row in available(models, role):
            if coverage(row) != coverage(expected):
                continue
            other = row["fields"]["activity"]
            ds = {}
            for name, field in (("p", "backbone_parameters"), ("a", "active_backbone_parameters"), ("ratio", "active_ratio")):
                if name in coords:
                    ds[name] = (abs(other[field] - primary[field])/limits["ratio_absolute"] if name == "ratio"
                                else abs(other[field]/primary[field]-1)/limits["parameter_relative"] if primary[field] else math.inf)
            if max(ds.values()) <= 1 + 1e-10:
                candidates.append((max(ds.values()), sum(ds.values()), row["case"]["model_id"]))
        nearest = min(candidates)[2] if candidates else None
        if members.get(role) != nearest:
            issues.append(role + " 与冻结容差内开发集最近邻不同")
    return issues


def audit_tuning(plan, d, rows, members):
    models = plan["design"]["bins"][d["key"][5:]]
    rates, seeds = plan["rates"], plan["dev_seeds"]
    slots = {(m, lr, s) for m in models for lr in rates for s in seeds}
    terminal, values, evidence, coverage_keys = set(), defaultdict(dict), set(), set()
    for task, m in members.items():
        r4 = m["contract"]["r4"]
        c = r4["case"]
        coord = c["model_id"], c["lr"], c["seed"]
        if r4["stage"] != "tune4" or coord not in slots:
            continue
        if m["control"] == "withdrawn":
            terminal.add(coord)
            continue
        row = rows.get(task)
        if usable(row):
            terminal.add(coord)
            values[coord[:2]][coord[2]] = row["fields"]["evaluation"]["nll"]
            evidence.add(task)
            coverage_keys.add(coverage(row))
    issues = []
    if slots != terminal or evidence != set(d["evidence"]):
        issues.append("粗调冻结候选、已回传证据或明确撤项的范围不完整")
    if len(coverage_keys) > 1:
        issues.append("粗调开发种子使用了不同的评估覆盖")
    ranking = sorted((sum(scores.values())/len(seeds), *choice) for choice, scores in values.items()
                     if set(scores) == set(seeds))[:2]
    chosen = [(m["mean_nll"], m["model"], m["lr"]) for m in d["members"]]
    if len(ranking) != len(chosen) or any(r[1:] != c[1:] or not close(r[0], c[0]) for r, c in zip(ranking, chosen)):
        issues.append("入选精调的两个配方与冻结开发集排序不同")
    return issues


def audit_budget(plan, d, decisions, rows, tuning_issues):
    problems = []
    band = d["key"][5:]
    selected = {m["role"]: (m["model"], m["lr"]) for m in d["members"]}
    required = set(plan["dev_seeds"])
    inputs = set()
    for family in BEST:
        tune = decisions.get("tune-" + band + "-" + family)
        if not tune:
            problems.append(f"{band}/{family} 缺少上游调参裁决")
            continue
        problems.extend(tuning_issues[tune["key"]])
        frozen_models = set(plan["design"]["bins"][band + "-" + family])
        nominated = {(m["model"], m["lr"]) for m in tune["members"]}
        require(all(m in frozen_models for m, _ in nominated), f"{band}/{family} 调参候选越过冻结预算带")
        values = defaultdict(dict)
        coverage_keys = set()
        for task in tune["tasks"]:
            row = rows.get(task)
            if usable(row):
                c = row["case"]
                require(row["stage"] == "tune24" and (c["model_id"], c["lr"]) in nominated and c["seed"] in required,
                        f"{band}/{family} 精调任务与冻结入选表不同")
                values[c["model_id"], c["lr"]][c["seed"]] = row["fields"]["evaluation"]["nll"]
                coverage_keys.add(coverage(row))
                inputs.add(task)
        if len(coverage_keys) > 1:
            problems.append(f"{band}/{family} 精调结果的选择集覆盖不同")
        if any(set(values[choice]) != required for choice in nominated):
            problems.append(f"{band}/{family} 精调配方缺少完整开发种子")
        order = sorted((sum(results.values())/len(results), model, lr) for (model, lr), results in values.items()
                       if set(results) == required)
        expected = tuple(order[0][1:]) if order else None
        if selected.get(family) != expected:
            problems.append(f"{band}/{family} 与同预算带的开发集均值排序不同")
        elif order and not close(next(m["mean_nll"] for m in d["members"] if m["role"] == family), order[0][0]):
            problems.append(f"{band}/{family} 入选配方的开发种子均值不同")
    if inputs != set(d["evidence"]):
        problems.append("同预算带裁决引用的选择证据与上游精调任务不符")
    return problems


def dev_matching(plan, decision):
    chosen = {m["role"]: m for m in decision["members"]}
    ev = {e["model"]: e for e in decision["evidence"].values()}
    if "tide" not in chosen or chosen["tide"]["model"] not in ev:
        return {}
    base = ev[chosen["tide"]["model"]]
    limits = plan["matching"]
    measured = {}
    for role, keys in (("dense_P", ("p",)), ("dense_A", ("a",)), ("moe_joint", ("p", "a", "ratio"))):
        if role not in chosen or chosen[role]["model"] not in ev:
            continue
        other = ev[chosen[role]["model"]]
        if any(base[k] <= 0 for k in keys if k != "ratio"):
            continue
        values = {k: other[k] - base[k] if k == "ratio" else other[k]/base[k] - 1 for k in keys}
        ok = base["coverage"] == other["coverage"] and all(abs(v) <= limits[
            "ratio_absolute" if k == "ratio" else "parameter_relative"] + 1e-10 for k, v in values.items())
        measured[role] = dict(differences=values, within_tolerance=ok, selection_tasks=[base["task"], other["task"]])
    return measured


def quantile(values, q):
    pos = (len(values)-1)*q
    lo = int(pos)
    return values[lo] + (values[min(lo+1, len(values)-1)] - values[lo])*(pos-lo)


def paired(pairs, seed_key, interval):
    """Crossed bootstrap: each draw uses one common resample of document groups across resampled paired seeds."""
    seeds = sorted(pairs)
    require(seeds and len({coverage(row) for pair in pairs.values() for row in pair}) == 1,
            "配对集合覆盖的文档组或有效 token 不一致")
    counts = coverage(pairs[seeds[0]][0])[-1]
    blocks = [i for i, n in enumerate(counts) if n]
    by_seed, deltas = {}, []
    for seed in seeds:
        primary, control = [row["fields"]["evaluation"] for row in pairs[seed]]
        deltas.append([r["nll_sum"] - l["nll_sum"] for l, r in zip(primary["groups"], control["groups"])])
        by_seed[str(seed)] = control["nll"] - primary["nll"]
    point = sum(by_seed.values())/len(seeds)
    ci = None
    if interval and len(seeds) >= 2 and len(blocks) >= 2:
        rng = random.Random(digest(seed_key))
        samples = []
        for _ in range(BOOTSTRAP_DRAWS):
            ids = rng.choices(blocks, k=len(blocks))
            total = sum(counts[i] for i in ids)
            sampled_seeds = rng.choices(range(len(seeds)), k=len(seeds))
            samples.append(sum(sum(deltas[s][i] for i in ids) for s in sampled_seeds)/(total*len(seeds)))
        samples.sort()
        ci = [quantile(samples, .025), quantile(samples, .975)]
    return dict(per_seed=by_seed, mean_delta=point, positive_seeds=sum(x > 0 for x in by_seed.values()),
                seeds=len(seeds), nonempty_document_blocks=len(blocks), tokens_per_seed=sum(counts), interval95=ci)


def scientific_groups(plan, decisions, rows, members_by_task, decision_audits):
    design = plan["design"]
    group_names = set(design["fixed_groups"]) | {"development-" + str(i+1) for i in range(len(design["development_pools"]))}
    group_names.update("best-b" + str(i) for i in range(len(design["budget_edges"])-1))
    result = {}
    exploration = {m["contract"]["r4"]["model_id"]: (task, m) for task, m in members_by_task.items()
                   if m["contract"]["r4"]["stage"] == "exploration24"}
    for key in sorted(group_names):
        d = decisions.get(key)
        if d is None:
            result[key] = dict(status="pending_decision")
            continue
        issues = list(decision_audits[key])
        members = {m["role"]: m for m in d["members"]}
        require(len(members) == len(d["members"]), f"{key} 重复的候选角色")
        strict, best = d["kind"] == "strict_pair", d["kind"] == "budget_best"
        if strict:
            issues.extend(audit_primary(plan, d, exploration, rows))
        if best:
            issues.extend(audit_budget(plan, d, decisions, rows, decision_audits))
        roles = STRICT if strict else BEST if best else tuple("scale_n" + str(plan["rows"][m]["n"])
                                                             for m in design["fixed_groups"][key])
        matching = dev_matching(plan, d) if strict else {}
        if strict and not all(matching.get(r, {}).get("within_tolerance") for r in STRICT[1:]):
            issues.append("开发集上的 P/A/r 严格配对不完整")
        if strict or best:
            expected_family = {r: ("transformer" if r.startswith("dense_") else "moe" if r == "moe_joint" else r) for r in roles}
            for role, member in members.items():
                require(role in roles and plan["rows"][member["model"]]["family"] == expected_family[role],
                        f"{key} 角色与模型家族不符")
                if role == "moe_joint" and plan["rows"][member["model"]].get("legacy_top1"):
                    issues.append("旧 top-1 不符合严格配对资格")
                evidence = [e for e in d["evidence"].values() if e["model"] == member["model"] and close(e["lr"], member["lr"])]
                expected_seeds = set(plan["dev_seeds"]) if best else {plan["exploration_seed"]}
                require(expected_seeds <= {e["seed"] for e in evidence}, f"{key} 入选配方缺少冻结种子的选择证据")
                required_stage = "tune24" if best else "exploration24"
                require(all(rows[e["task"]]["stage"] == required_stage for e in evidence if e["task"] in rows),
                        f"{key} 选择证据的训练阶段不同")
        index = {}
        allowed = set(d["tasks"])
        for task in allowed & rows.keys():
            row = rows[task]
            if row["stage"] != "confirmation" or not usable(row):
                continue
            c, p = row["case"], rows.get(row["case"]["parent_task"])
            if not usable(p) or p["task"] not in allowed:
                continue
            coord = (c["model_id"], c["lr"], c["seed"], p["stage"])
            require(coord not in index, f"{key} 同一配方、种子与父阶段有多条确认回执")
            index[coord] = row
        endpoints = {}
        for line, stages, seeds in (("development", ("long96", "continue128"), [plan["exploration_seed"]]),
                                    ("formal", ("formal96", "formal128"), plan["formal_seeds"] if key in design["core"] else [])):
            for stage in stages if seeds else ():
                views, ids, missing = {}, {}, []
                for role in roles:
                    member = members.get(role)
                    by_seed = {}
                    for seed in seeds:
                        r = index.get((member["model"], member["lr"], seed, stage)) if member else None
                        if r:
                            require(r["fields"]["tokens"] == plan["stages"][stage], "确认回执的训练 token 终点不符")
                            by_seed[seed] = r
                        else:
                            missing.append([role, seed])
                    views[role] = by_seed
                    ids[role] = {str(s): v["task"] for s, v in by_seed.items()}
                problems = list(issues)
                if d["details"].get("missing_roles") or d["status"] != "qualified" and not d["details"].get("withdrawn"):
                    problems.append("冻结裁决未取得全部角色或存在撤项")
                if missing:
                    problems.append("确认回执不全")
                same = {coverage(r) for group in views.values() for r in group.values()}
                if len(same) > 1:
                    problems.append("确认数据的覆盖摘要或文档组计数不同")
                comparisons = {}
                confirmed_activity = {}
                if strict or best:
                    for role in roles[1:]:
                        common = views["tide"].keys() & views[role].keys()
                        pairs = {s: (views["tide"][s], views[role][s]) for s in common}
                        if pairs and len({coverage(v) for pair in pairs.values() for v in pair}) == 1:
                            comparisons[role] = paired(pairs, [plan["batch"], key, stage], interval=line == "formal" and not problems)
                        if strict:
                            confirmed_activity[role] = {}
                            for seed, (left, right) in pairs.items():
                                l, r = left["fields"]["activity"], right["fields"]["activity"]
                                drift = dict(p_relative=r["backbone_parameters"]/l["backbone_parameters"]-1,
                                             a_relative=(r["active_backbone_parameters"]/l["active_backbone_parameters"]-1
                                                         if l["active_backbone_parameters"] else None),
                                             ratio_absolute=r["active_ratio"]-l["active_ratio"])
                                coords = {"dense_P": ["p_relative"], "dense_A": ["a_relative"],
                                          "moe_joint": ["p_relative", "a_relative", "ratio_absolute"]}[role]
                                drift["within_development_tolerance"] = all(drift[k] is not None and abs(drift[k]) <=
                                    plan["matching"]["ratio_absolute" if k == "ratio_absolute" else "parameter_relative"]+1e-10
                                    for k in coords)
                                confirmed_activity[role][str(seed)] = drift
                status = "incomplete" if problems else "development" if line == "development" else "measured"
                if strict and not problems and line == "formal":
                    cis = [comparisons[role]["interval95"] for role in roles[1:] if role in comparisons]
                    status = "confirmed_tide_advantage" if len(cis) == len(roles)-1 and all(ci and ci[0] > 0 for ci in cis) else "unresolved"
                endpoints[stage] = dict(line=line, status=status, target_tokens=plan["stages"][stage],
                                        task_ids=ids, missing=missing, issues=problems, control_minus_tide_nll=comparisons,
                                        heldout_activity_differences=confirmed_activity)
        result[key] = dict(kind=d["kind"], status=d["status"], members=d["members"],
                           selection_issues=issues, development_matching=matching, endpoints=endpoints)
    return result


def crossovers(plan, rows):
    models = plan["design"]["crossover"]
    observations = {}
    for r in rows.values():
        if usable(r) and r["stage"] in ("batch12", "batch48"):
            c = r["case"]
            coord = (c["model_id"], c["seed"], r["stage"], c["update_tokens"])
            require(coord not in observations, "批量交叉试验的配方重复")
            observations[coord] = r
    result = []
    for model in models:
        for seed in plan["dev_seeds"]:
            for kind, left, right in (("equal_tokens", "batch12", "batch12"),
                                      ("equal_tokens", "batch48", "batch48"),
                                      ("equal_optimizer_updates", "batch12", "batch48")):
                l = observations.get((model, seed, left, 512))
                r = observations.get((model, seed, right, 2048))
                rec = dict(model=model, seed=seed, comparison=kind, stages=[left, right], update_tokens=[512, 2048],
                           tasks=[v["task"] if v else None for v in (l, r)], status="missing")
                if l and r:
                    lf, rf = l["fields"], r["fields"]
                    tokens = [lf["tokens"], rf["tokens"]]
                    steps = [lf["optimizer_steps"], rf["optimizer_steps"]]
                    same = (tokens[0] == tokens[1]) if kind == "equal_tokens" else (steps[0] == steps[1])
                    rec.update(training_tokens=tokens, optimizer_steps=steps)
                    same_data = (coverage(l) == coverage(r) and l["case"]["lr"] == r["case"]["lr"]
                                 and l["case"]["precision"] == r["case"]["precision"])
                    if same_data and same:
                        rec.update(status="paired", large_minus_small_nll=rf["evaluation"]["nll"] - lf["evaluation"]["nll"])
                    else:
                        rec["status"] = "incomparable_coverage_or_budget"
                result.append(rec)
    return result


def graph_summary(row):
    f = row["fields"]
    work = f["work"]
    traffic = work.get("tide_edge_traffic")
    result = dict(task=row["task"], nll=f["evaluation"]["nll"], activity=f["activity"],
                  physical_forward_counts=work.get("physical_forward_counts"),
                  sampled_effective_tokens=work.get("sampled_effective_tokens"))
    if not traffic:
        return dict(result, graph=None, traffic_by_distance=None)
    graph = traffic["graph"]
    require(sha(graph["degree_sha256"]) and sha(graph["edges_sha256"]), "图或顶点度序列摘要无效")
    bins = defaultdict(Counter)
    for key, counts in traffic["by_layer_and_distance"].items():
        _, distance = key.split("/")
        require(all(type(counts[k]) is int and counts[k] >= 0 for k in ("edges", "observed_slots", "positive_messages"))
                and counts["positive_messages"] <= counts["observed_slots"] and number(counts["received_mass"])
                and counts["received_mass"] >= 0, "边流量实测计数无效")
        for field in ("edges", "observed_slots", "positive_messages", "received_mass"):
            bins[distance][field] += counts[field]
    if "edges" in graph:
        require(sum(b["edges"] for b in bins.values()) == graph["edges"], "静态边覆盖与完整图不一致")
    return dict(result, graph=graph, traffic_by_distance={k: dict(v) for k,v in bins.items()})


def scale_comparisons(plan, rows):
    models = plan["rows"]
    cells = defaultdict(dict)
    for m in models.values():
        if m.get("locality") in ("local", "rewired"):
            coord = (m["topology"], m["width"], m["n"], m["budget_mode"], m["k"], m.get("memory"), "exploration24",
                     "fineweb", plan["exploration_seed"], plan["default_lr"], plan["default_update_tokens"],
                     plan["stages"]["exploration24"], plan.get("precision", "fp32"), "selection")
            cells[coord] = {}
    for row in rows.values():
        c, f = row["case"], row["fields"]
        m = models[c["model_id"]]
        if (not usable(row) or m.get("locality") not in ("local", "rewired") or
                row["stage"] not in ("exploration24", "long96", "continue128", "formal96", "formal128", "confirmation")):
            continue
        coord = (m["topology"], m["width"], m["n"], m["budget_mode"], m["k"], m.get("memory"), row["stage"],
                 f["corpus"], c["seed"], c["lr"], c["update_tokens"], f["tokens"], c["precision"], f["evaluation"]["split"])
        require(m["locality"] not in cells[coord], "同一规模试验包含重复结构条件")
        cells[coord][m["locality"]] = row
    result = []
    axes = ("topology", "width", "n", "budget_mode", "k", "memory", "stage", "corpus", "seed", "lr", "update_tokens",
            "training_tokens", "precision", "split")
    for coord, pair in sorted(cells.items(), key=lambda item: repr(item[0])):
        detail = {k: graph_summary(v) for k, v in pair.items()}
        info = dict(zip(axes, coord))
        info.update(arms=detail, missing=sorted({"local", "rewired"} - pair.keys()),
                    line="formal" if coord[8] in plan["formal_seeds"] else "development")
        if len(pair) < 2:
            info["status"] = "missing"
        elif coverage(pair["local"]) != coverage(pair["rewired"]):
            info["status"] = "incomparable_coverage"
        else:
            local, rewired = detail["local"], detail["rewired"]
            graphs = [v["graph"] for v in (local, rewired)]
            same_degree = all(graphs) and graphs[0]["degree_sha256"] == graphs[1]["degree_sha256"]
            changed = all(graphs) and graphs[0]["edges_sha256"] != graphs[1]["edges_sha256"]
            status = ("unmeasured_graph" if not all(graphs) else "degree_mismatch" if not same_degree
                      else "same_edges" if not changed else "matched_rewire")
            info.update(status=status, degree_preserved=same_degree if all(graphs) else None,
                        changed_edges=changed if all(graphs) else None,
                        rewired_minus_local_nll=rewired["nll"] - local["nll"])
        result.append(info)
    return result


def scale_series(locality):
    studies = defaultdict(lambda: defaultdict(dict))
    axes = ("topology", "width", "budget_mode", "memory", "stage", "corpus", "seed", "lr", "update_tokens",
            "training_tokens", "precision", "split", "line")
    for pair in locality:
        coord = tuple(pair[k] for k in axes)
        for arm in ("local", "rewired"):
            result = pair["arms"].get(arm)
            point = dict(k=pair["k"], task=result["task"] if result else None)
            if result:
                a = result["activity"]
                point.update(nll=result["nll"], p=a["backbone_parameters"], a=a["active_backbone_parameters"],
                             active_ratio=a["active_ratio"], physical_forward_counts=result["physical_forward_counts"])
            studies[coord][arm][pair["n"]] = point
    return [dict(zip(axes, coord), arms={arm: [dict(n=n, **point) for n, point in sorted(points.items())]
                for arm, points in families.items()})
            for coord, families in studies.items()]


def costs(rows):
    total = Counter()
    missing, by_task = Counter(), {}
    for key, row in rows.items():
        f, raw = row["fields"], row["raw"]
        res, c = f["resources"], row["case"]
        parent = rows.get(c.get("parent_task"))
        prefix = parent["fields"]["resources"] if parent else {}
        rec = {}
        for src, name in (("train_seconds", "accepted_segment_train_seconds"), ("chip_seconds", "accepted_segment_train_chip_seconds")):
            value = res.get(src)
            if not number(value) or c.get("parent_task") and (not parent or not number(prefix.get(src))):
                rec[name] = None
            else:
                delta = value - prefix.get(src, 0)
                require(delta >= -1e-8, f"{key} 已接受训练成本小于父前缀")
                rec[name] = max(0, delta)
        rec.update(latest_generation_wall_seconds=raw.get("wall_seconds"),
                   known_previous_attempt_wall_seconds=raw.get("previous_attempt_seconds"),
                   previous_attempt_time_incomplete=raw.get("previous_attempt_time_missing"),
                   accepted_trajectory_training_seconds=raw.get("training_seconds"),
                   previous_accepted_prefix_seconds=raw.get("previous_accepted_training_seconds"))
        for name in ("accepted_segment_train_seconds", "accepted_segment_train_chip_seconds",
                     "latest_generation_wall_seconds", "known_previous_attempt_wall_seconds"):
            if rec[name] is None:
                missing[name] += 1
            else:
                require(number(rec[name]) and rec[name] >= 0, f"{key} 运行成本无效")
                total[name] += rec[name]
        if rec["previous_attempt_time_incomplete"] is not False:
            missing["previous_attempt_wall_partial"] += 1
        by_task[key] = rec
    return dict(known_sum=dict(total), missing_or_incomplete_tasks=dict(missing), by_task=by_task,
                scope="accepted tasks including later withdrawals. Training deltas count shared parents once. "
                      "Wall time includes evaluation, checkpoints and runtime; concurrent tasks overlap. "
                      "Earlier attempt wall times include resumed work and must not be added to training deltas. "
                      "Outstanding or failed-only tasks have no accepted cost receipt.")


def bridge(plan, rows):
    result = {}
    for model in plan["design"]["bridge"]:
        relevant = [r for r in rows.values() if usable(r) and r["case"]["model_id"] == model]
        wt = [r["task"] for r in relevant if r["stage"] == "bridge12"]
        fw = [r["task"] for r in relevant if r["case"]["corpus"] == "fineweb" and
              r["fields"]["tokens"] == plan["stages"]["bridge12"] and r["fields"]["evaluation"]["split"] == "selection"]
        result[model] = dict(wikitext=sorted(wt), fineweb_at_equal_training_tokens=sorted(fw))
    return dict(scope="两个语料各自的选择集与词分布不同。列出可追溯的同训练预算记录，各自报告 NLL。",
                by_model=result)


def build_report(plan, packet, models=None):
    sites, members, rows, decisions, plan_sha = receipt_rows(plan, packet)
    if models is not None:
        require(plan.get("model_table_sha256") == digest(models) and plan["rows"].keys() == models.keys() and
                all(plan["rows"][m]["model_sha256"] == digest(s) for m,s in models.items()), "额外模型表与研究冻结摘要不同")
    catalog = {m: {k: record[k] for k in ("family", "source", "identity", "width", "backbone", "full_parameters",
                "model_sha256", "topology", "locality", "n", "k", "budget_mode", "memory") if k in record}
               for m, record in plan["rows"].items()}
    if models is not None:
        for model, spec in models.items():
            catalog[model]["spec"] = spec
    by_stage = defaultdict(Counter)
    outstanding = {}
    for task, m in members.items():
        stage = m["contract"]["r4"]["stage"]
        by_stage[stage]["total"] += 1
        by_stage[stage][m["control"] if m["control"] != "active" else m["state"]] += 1
        if m["state"] != "accepted":
            outstanding[task] = dict(stage=stage, model=m["contract"]["r4"]["model_id"],
                    **{k: m[k] for k in ("control", "state", "generation", "reason", "error") if k in m})
    task_table = {}
    for key, row in sorted(rows.items()):
        f, c, raw = row["fields"], row["case"], row["raw"]
        task_table[key] = dict(site=row["site"], stage=row["stage"], line=row["line"], control=row["control"],
                               model=f["model_id"], family=f["family"], seed=f["seed"], corpus=f["corpus"],
                               dataset_id=f["dataset_id"], lr=c["lr"], update_tokens=c["update_tokens"],
                               training_tokens=f["tokens"], optimizer_steps=f["optimizer_steps"], segment_steps=f["segment_steps"],
                               plan_sha256=f["plan_sha256"], generation=raw["generation"],
                               checkpoint=f["checkpoint"], parent=f["parent"], missing_ancestry=row["missing_ancestry"],
                               policy_additions=row["policy_additions"],
                               evaluation=f["evaluation"], activity=f["activity"], work=f["work"],
                               training_history={field:raw.get(field) for field in ("partial", "nll", "spikes", "batches", "selection")},
                               variant=raw["variant"], program_revision=raw.get("program_revision"),
                               release=raw.get("release"), resources=f["resources"])
    audits = {k: selection_status(plan, d, rows) for k, d in decisions.items()}
    for key, d in decisions.items():
        if d["kind"] == "tuning":
            audits[key].extend(audit_tuning(plan, d, rows, members))
    decision_evidence = {k: dict(kind=d["kind"], status=d["status"], selection_issues=audits[k],
                                 evidence_tasks=sorted(d["evidence"]), members=d["members"], details=d["details"])
                         for k, d in sorted(decisions.items())}
    explored = {r["case"]["model_id"] for r in rows.values() if usable(r) and r["stage"] == "exploration24"}
    locality = scale_comparisons(plan, rows)
    return dict(schema="tide.r4.analysis.v1", batch=plan["batch"], research_sha256=plan_sha,
                receipt_sha256=packet["sha256"], baseline=packet["baseline"], implementation=packet["implementation"],
                model_sources=dict(Counter(r["resources"]["model_source_sha256"] for r in task_table.values())),
                receipts={s: dict(final=d["final"], revision=d["plan"]["revision"]) for s, d in sites.items()},
                policies={s: [dict(step=i, sha256=digest(step), added=[t["id"] for t in step.get("add", [])],
                    operations={k:v for k,v in step.items() if k != "add"}) for i, step in enumerate(d.get("policies", []), 1)]
                    for s, d in sites.items()},
                model_catalog=catalog, outstanding=outstanding,
                candidate_coverage=dict(frozen=len(plan["rows"]), by_source=dict(Counter(r["source"] for r in plan["rows"].values())),
                                        accepted_exploration=len(explored), outstanding_exploration=sorted(plan["rows"].keys()-explored)),
                stage_coverage={k: dict(v) for k, v in by_stage.items()}, decisions=decision_evidence,
                groups=scientific_groups(plan, decisions, rows, members, audits), batch_crossover=crossovers(plan, rows),
                locality_and_scale=locality, scale_series=scale_series(locality), bridge=bridge(plan, rows), costs=costs(rows),
                accepted_tasks=task_table,
                methods=dict(comparison="control minus Tide held-out next-token NLL, positive favors Tide. "
                             "Budget winners and strict parameter/activity matches are reported separately.",
                             interval=f"Pointwise 95% percentile bootstrap ({BOOTSTRAP_DRAWS} deterministic draws) over "
                             "paired training seeds and common nonempty document-index blocks. Within each seed use "
                             "token-weighted NLL; give each seed equal weight. No multiplicity adjustment. "
                             "No noninferiority margin specified; overlapping zero is unresolved.",
                             activity="Selection-set P/A/r determines strict matches; report confirmation activity for drift.",
                             policy="Explicitly added tasks and their descendants remain individually addressable. "
                             "They do not qualify for the preregistered comparisons. Priority changes preserve eligibility.",
                             resource="Rank HBM is allocator peak, RSS is process peak. Logical collective operand bytes "
                             "do not measure physical fabric traffic. FLOPs and physical interconnect bytes are unmeasured. "
                             "Phase seconds are synchronized samples; process I/O and checkpoints are recorded with their scope.",
                             receipt="Hash and research consistency checks here; job.py import validates package identity, "
                             "workload revision history, frozen contracts and multi-site ownership against the local release."))


def text_report(report):
    count = report["candidate_coverage"]
    lines = [report["batch"], f"接受 {len(report['accepted_tasks'])} 项，探索模型 {count['accepted_exploration']}/{count['frozen']}。",
             "差值为对照减去 Tide 的 NLL，正值表示 Tide 的 NLL 更低。方括号给出逐比较的 95% 配对区间。"]
    labels = dict(confirmed_tide_advantage="确认集全对照优势", unresolved="未确认全对照优势",
                  incomplete="证据不全", development="开发种子", measured="已测量")
    for site, detail in sorted(report["receipts"].items()):
        lines.append(f"{site}  清单修订 {detail['revision']}  " + ("已封存" if detail["final"] else "部分快照"))
    for stage, tally in sorted(report["stage_coverage"].items()):
        lines.append(f"{stage}  已接受 {tally.get('accepted', 0)}/{tally['total']}  撤项 {tally.get('withdrawn', 0)}")
    for key, d in report["groups"].items():
        if "endpoints" not in d:
            lines.append(f"{key}  等待冻结裁决")
            continue
        for stage, e in d["endpoints"].items():
            deltas = []
            for role, value in e["control_minus_tide_nll"].items():
                ci = value["interval95"]
                interval = f" [{ci[0]:+.5f}, {ci[1]:+.5f}]" if ci else ""
                deltas.append(f"{role} {value['mean_delta']:+.5f}{interval} (n={value['seeds']})")
            lines.append(f"{key}  {stage}  {labels[e['status']]}  缺 {len(e['missing'])}  " + "  ".join(deltas))
    costs_known = report["costs"]["known_sum"]
    lines.append(f"已接受训练段 {costs_known.get('accepted_segment_train_chip_seconds', 0)/3600:.3f} 芯片小时"
                 f"（缺测任务 {report['costs']['missing_or_incomplete_tasks'].get('accepted_segment_train_chip_seconds', 0)}）。")
    return "\n".join(lines)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--research", required=True, type=Path, help="发行包中的冻结 research.json")
    p.add_argument("--input", required=True, type=Path, help="job.py snapshot 或 import 输出，支持 .json.gz")
    p.add_argument("--models", type=Path, help="包含各结构完整参数的冻结 models.json。默认读取 research.json 同目录下的模型表")
    p.add_argument("--output", type=Path, help="写入包含逐项证据的完整分析 JSON，支持 .json.gz")
    p.add_argument("--json", action="store_true", help="在标准输出显示完整 JSON")
    args = p.parse_args(argv)
    try:
        research = load(args.research)
        models_path = args.models
        if models_path is None and research.get("model_table_sha256"):
            adjacent = args.research.with_name("models.json")
            models_path = adjacent if adjacent.is_file() else None
        if args.output and args.output.resolve() in {p.resolve() for p in (args.input, args.research, models_path) if p}:
            raise ValueError("分析输出需要独立的文件路径")
        report = build_report(research, load(args.input), load(models_path) if models_path else None)
        if args.output:
            opener = gzip.open if args.output.suffix == ".gz" else open
            with tempfile.NamedTemporaryFile(dir=args.output.parent, delete=False) as handle:
                path = Path(handle.name)
            try:
                with opener(path, "wt", encoding="utf-8") as f:
                    json.dump(report, f, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(",", ":"))
                    f.write("\n")
                os.replace(path, args.output)
            finally:
                path.unlink(missing_ok=True)
        print(json.dumps(report, ensure_ascii=False, sort_keys=True, allow_nan=False) if args.json else text_report(report))
    except (ValueError, KeyError, TypeError, OSError) as exc:
        p.exit(2, f"R4 审阅失败  {exc}\n")


if __name__ == "__main__":
    main()
