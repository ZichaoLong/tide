"""Export the R3 model definitions, measured activity and auditable training recipes."""
import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha256
import json
import math
from pathlib import Path
import re
from statistics import median
import sys
import tarfile

from verify_r3_frozen_review import CAMPAIGN, MERGED_SHA, REPORTS, ROOT, read_bundle, require


EVIDENCE = ROOT / "docs/evidence"
ROLES = ("dense_total", "dense_active", "moe_joint")
TRAINING_FIELDS = (
    "model", "init_recipe", "seed", "batch_size", "lr", "grad_clip", "weight_decay",
    "warmup_tokens", "lr_floor_ratio", "schedule_tokens", "sequence_length", "stream_chunks",
    "auxiliary_loss_weight", "precision", "target_tokens", "source_identity",
)


def training_records(paths, files):
    records = {}
    with tarfile.open(EVIDENCE / "r3-c945-training-records.tar.gz", "r|gz") as archive:
        for member in archive:
            path = member.name
            require(path in paths and path not in records and member.isfile(), path)
            raw = archive.extractfile(member).read()
            digest = sha256(raw).hexdigest()
            require(Path(path).stem == digest and files[path] == {"sha256": digest, "size": len(raw)}, path)
            entry = json.loads(raw)
            if path.startswith("specs/"):
                task, = (t for t in entry["tasks"].values() if t["seed"] == 2026112011)
                keep = ("model", "source", "original_batch", "formal_sha256", "cases")
                records[path] = {**{k: entry[k] for k in keep}, "formal_task": task}
            elif "validation_final" in entry:
                keep = ("model_id", "id", "status", "task_sha256", "validation_final", "training")
                records[path] = {k: entry[k] for k in keep}
            else:
                records[path] = {k: entry[k] for k in ("id", "model_id", *TRAINING_FIELDS)}
    require(records.keys() == paths, "training record roster")
    return records


def site_cohorts(paths, merged):
    entries = {}
    for path in paths:
        raw = path.read_bytes()
        cohort = json.loads(raw)
        scope = cohort["scope"]
        site = scope["site"]
        require(sha256(raw).hexdigest() == merged["sources"][site]["site_seal_sha256"]
                and scope["release"] == merged["release"], f"site seal digest differs: {path}")
        expected = {m for m, r in merged["models"].items() if r["formal_site"] == site}
        require(cohort["models"].keys() == set(scope["models"]) == expected
                and len(scope["models"]) == len(expected) == merged["sources"][site]["models"], f"site roster: {site}")
        for mid, entry in cohort["models"].items():
            result = merged["models"][mid]
            require(entry["binding"] == result["binding"] and entry["selection_nll"] == result["selected_nll"]
                    and entry["seed"] == 2026112011 and entry["tokens"] == 12582912, mid)
            entries[mid] = entry
    return entries


def case_options(spec, task):
    options = []
    length = task["sequence_length"]
    small = task["batch_size"]
    for name, case in spec["cases"].items():
        if case["kind"] != "formal":
            continue
        batch = case["batch"]
        quantum = math.lcm(small, batch) * length * task["stream_chunks"]
        prefix = (case["start"] + quantum - 1) // quantum * quantum
        suffix = case["target"] - prefix
        require(prefix == 2**20 and suffix >= 0 and suffix % (batch * length) == 0, name)
        steps = prefix // (small * length) + suffix // (batch * length)
        options.append(dict(case=name, batch=batch, ranks=case["ranks"], total_steps=steps))
    return sorted(options, key=lambda x: (x["batch"], x["ranks"]))


def endpoint(mid, observation, records):
    task = records["audit/by-sha/" + observation["taskSHA"]]
    result = records["audit/by-sha/" + observation["resultSHA"]]
    training = result["training"]
    score = result["validation_final"]
    require(task["model_id"] == result["model_id"] == mid and task["id"] == result["id"]
            and result["status"] == "completed" and result["task_sha256"] == observation["taskSHA"]
            and score["split"] == "selection" and score["nll"] == observation["nll"]
            and score["tokens"] == observation["evalTokens"] and training["steps"] == observation["steps"]
            and training["tokens"] == task["target_tokens"] == observation["tokens"]
            and task["batch_size"] == observation["batch"] and task["lr"] == observation["lr"]
            and task["seed"] == observation["seed"], f"training endpoint: {mid}")
    return task


def build_rows(extra_cohorts):
    raw = (ROOT / "merged.json").read_bytes()
    require(sha256(raw).hexdigest() == MERGED_SHA, "merged.json digest")
    merged = json.loads(raw)
    frozen, files = read_bundle(merged)
    html = (REPORTS / "r3-stage-a-subjects.html").read_text(encoding="utf-8")
    atlas = json.loads(re.search(r'<script id="subject-data" type="application/json">(.*?)</script>', html, re.S)[1])
    measured = {r["id"]: r for r in atlas["subjects"] + list(atlas["controls"].values())}
    study = frozen["study.json"]
    manifest = frozen[CAMPAIGN + "model-manifest.json"]
    audit = frozen[CAMPAIGN + "stage-a-report.json"]
    entries = site_cohorts([EVIDENCE / "r3-c945-local-cohort.json", ROOT / "site-cohort.json", *extra_cohorts], merged)
    require(entries.keys() == merged["models"].keys(), "formal site cohorts do not cover the merged roster")
    with (EVIDENCE / "r3-c945-target-formal-observations.csv").open(newline="", encoding="utf-8") as stream:
        field = {r["model"]: r for r in csv.DictReader(stream)}
    paths = {f"specs/{r['binding']}.json" for r in merged["models"].values()}
    for item in measured.values():
        observations = list(item["stages"]["a3"])
        if "legacyB" in item:
            observations.append(item["legacyB"])
        paths.update("audit/by-sha/" + p[key] for p in observations for key in ("taskSHA", "resultSHA"))
    records = training_records(paths, files)
    matches = {}
    for match in merged["matches"]:
        matches.setdefault(match["subject"], {})[match["kind"]] = match["control"]
    rows = []
    for model in manifest["models"]:
        mid = model["id"]
        result = merged["models"][mid]
        item = measured[mid]
        binding = result["binding"]
        spec = records[f"specs/{binding}.json"]
        task = spec["formal_task"]
        definition = task["model"]
        require(spec["model"] == task["model_id"] == mid and definition == model["model"]
                and binding == study["models"][mid]["binding"] and spec["source"] == study["models"][mid]["source"]
                and task["seed"] == manifest["formal_seed"]
                and spec["original_batch"] == task["batch_size"] == study["models"][mid]["original"], mid)
        a3 = [endpoint(mid, o, records) for o in item["stages"]["a3"]]
        require(len(a3) == 2 and a3[0]["model"] == a3[1]["model"]
                and all(t["lr"] == task["lr"] and t["batch_size"] == task["batch_size"] for t in a3), mid)
        before, after = a3[0]["model"].get("config", {}), definition.get("config", {})
        changes = {k: [before.get(k), after.get(k)] for k in sorted(before.keys() | after.keys())
                   if before.get(k) != after.get(k)}
        old = item.get("legacyB")
        require((old is not None) == (mid in study["completed"]), mid)
        if old:
            previous = endpoint(mid, old, records)
            receipt = study["completed"][mid]
            require(all(previous[k] == task[k] for k in TRAINING_FIELDS)
                    and old["taskSHA"] == spec["formal_sha256"] == receipt["fingerprint"]
                    and old["resultSHA"] == receipt["result"] == result["original_result"]
                    and old["nll"] == result["original_nll"], f"old B receipt: {mid}")
        options = case_options(spec, task)
        entry = entries[mid]
        selected, = (o for o in options if o["case"] == entry["case"])
        require(entry["old_formal_sha256"] == spec["formal_sha256"]
                and len(entry["checkpoint_sha256"]) == selected["ranks"], mid)
        observation = field.get(mid, {})
        observed_case = {}
        if observation:
            require(observation["binding"] == binding and int(observation["target_tokens"]) == task["target_tokens"]
                    and result["formal_site"] == "target-npu", mid)
            observed_case, = (o for o in options if o["case"] == observation["case"])
        counts = audit["selected"][mid]["activity"]
        active = counts["mean_active_backbone_parameters"]
        vocab = counts["vocabulary_parameters"]
        whole = counts["whole_model_parameters"]
        backbone = counts["backbone_total_parameters"]
        require(whole == backbone + vocab and active == audit["measured_activity"][mid]["mean_active_backbone_parameters"]
                and counts["measured_external_tokens"] == item["samples"], mid)
        controls = matches.get(mid, {})
        wins = sum(result["confirmation_nll"] < merged["models"][c]["confirmation_nll"] for c in controls.values())
        work = item.get("work")
        rows.append(dict(
            model=mid, family=definition["family"], formal_site=result["formal_site"],
            selection_nll=result["selected_nll"], confirmation_nll=result["confirmation_nll"],
            confirmation_wins=wins if controls else None, **{k: controls.get(k) for k in ROLES},
            binding=binding, source=spec["source"], architecture=definition,
            a3_to_formal_config_changes=changes, whole_parameters=whole, vocabulary_parameters=vocab,
            backbone_parameters=backbone, a3_mean_active_backbone=active,
            a3_active_backbone_ratio=active / backbone, a3_active_whole_ratio=(active + vocab) / whole,
            a3_sample_tokens=item["samples"], a3_full_over_slots=work["full"] / work["slots"] if work else None,
            a3_full_over_candidates=work["full"] / work["candidates"] if work else None,
            a3_full_per_token=work["full"] / work["tokens"] if work else None,
            formal_seed=task["seed"], formal_train_tokens=task["target_tokens"], sequence_length=task["sequence_length"],
            prefix_tokens=2**20, prefix_global_batch=task["batch_size"], peak_lr=task["lr"],
            warmup_tokens=task["warmup_tokens"], schedule_tokens=task["schedule_tokens"],
            lr_floor_ratio=task["lr_floor_ratio"],
            weight_decay=task["weight_decay"], grad_clip=task["grad_clip"], precision=task["precision"],
            suffix_options=options, sealed_case=selected["case"], sealed_suffix_batch=selected["batch"],
            sealed_ranks=selected["ranks"], total_steps_from_sealed_case=selected["total_steps"],
            field_observed_case=observed_case.get("case"), field_observation_status=observation.get("status"),
            field_progress_tokens=observation.get("progress_tokens") or None,
            total_steps_if_observed_case_completed=observed_case.get("total_steps"),
            old_b_recorded_steps=old["steps"] if old else None, old_b_selection_nll=result["original_nll"],
            new_minus_old_selection_nll=result["delta"],
        ))
    require(len(rows) == len(measured) == len(merged["models"]) == 466, "formal roster")
    return rows


def compare_sealed(rows):
    models = {r["model"]: r for r in rows}
    old = [r for r in rows if r["old_b_recorded_steps"] is not None]
    paired = defaultdict(list)
    for row in old:
        key = (row["prefix_global_batch"], row["sealed_suffix_batch"],
               row["old_b_recorded_steps"], row["total_steps_from_sealed_case"])
        paired[key].append(row["new_minus_old_selection_nll"])
    print(f"旧 B 与新 B 配对 {len(old)} 个。旧步数取训练实录，新步数按已封存的正式配方计算。")
    for (small, suffix, old_steps, new_steps), deltas in sorted(paired.items()):
        print(f"  全局 batch {small} → {suffix}，更新 {old_steps:,} → {new_steps:,}，{len(deltas)} 对，新 B 选择集 NLL 更高 "
              f"{sum(x > 0 for x in deltas)} 对，差值中位数 {median(deltas):+.6f}")
    one_rank = [r for r in old if r["sealed_ranks"] == 1]
    worse_on_one_rank = sum(r["new_minus_old_selection_nll"] > 0 for r in one_rank)
    print(f"新 B 后段用单 rank 的 {len(one_rank)} 对中，选择集 NLL 更高 {worse_on_one_rank} 对")
    subjects = [r for r in rows if r["confirmation_wins"] is not None]
    winners = [r for r in subjects if r["confirmation_wins"] == 3]
    winner_controls = {r[role] for r in winners for role in ROLES}
    winning_controls = {r[role] for r in subjects for role in ROLES
                        if models[r[role]]["confirmation_nll"] < r["confirmation_nll"]}
    for family, label in (("transformer", "Dense"), ("moe", "MoE")):
        controls = [r for r in rows if r["family"] == family]
        all_batches = Counter(r["sealed_suffix_batch"] for r in controls)
        winner_batches = Counter(r["sealed_suffix_batch"] for r in controls if r["model"] in winner_controls)
        winless_batches = Counter(r["sealed_suffix_batch"] for r in controls if r["model"] not in winning_controls)
        print(f"{label} 正式后段全局 batch，全部 / 三项全胜 Tide 的对照 / 全部自身配对中零胜的对照（均去重）")
        for batch, total in sorted(all_batches.items()):
            print(f"  batch {batch}，{total} / {winner_batches[batch]} / {winless_batches[batch]} 个")
    fields = ("prefix_tokens", "prefix_global_batch", "sealed_suffix_batch", "total_steps_from_sealed_case",
              "peak_lr", "warmup_tokens", "schedule_tokens", "lr_floor_ratio", "formal_seed", "formal_train_tokens",
              "sequence_length")
    same = []
    for row in subjects:
        group = [row, *(models[row[k]] for k in ROLES)]
        if len({tuple(r[k] for k in fields) for r in group}) == 1:
            same.append(row)
    print(f"{len(subjects)} 个 Tide 中，与三项对照两段全局 batch、累计步数、LR 曲线、种子与暴露相同 {len(same)} 个，"
          f"确认集三项全胜 {sum(r['confirmation_wins'] == 3 for r in same)} 个")
    for row in same:
        print(f"  {row['model']}，确认集胜过 {row['confirmation_wins']} 项对照")
    steps = "total_steps_from_sealed_case"
    fewer_than_all = [r for r in subjects if all(r[steps] < models[r[k]][steps] for k in ROLES)]
    print(f"更新比三项对照都少的 Tide 有 {len(fewer_than_all)}/{len(subjects)} 个，"
          f"在三项全胜者中有 {sum(r['confirmation_wins'] == 3 for r in fewer_than_all)}/{len(winners)} 个")
    for role in ROLES:
        differences = [r[steps] - models[r[role]][steps] for r in winners]
        print(f"  {role}，Tide 更新较少 / 相同 / 较多 "
              f"{sum(d < 0 for d in differences)} / {differences.count(0)} / {sum(d > 0 for d in differences)}")


def main():
    parser = argparse.ArgumentParser(description="从 R3 冻结原件查询模型、A3 活动和正式配方，空栏保留现场缺测。")
    parser.add_argument("--site-cohort", type=Path, action="append", default=[], metavar="JSON",
                        help="额外核验一份终包的 site-cohort.json，默认已读取仓内两站原件")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--winners", action="store_true", help="导出 33 个确认集全胜主体及其用到的对照 CSV")
    group.add_argument("--compare", action="store_true", help="按已封存的实际配方汇总旧新差距与等配方对照")
    group.add_argument("--model", metavar="ID", help="查看一个模型的完整 JSON，包括结构与候选步数")
    args = parser.parse_args()
    rows = build_rows(args.site_cohort)
    if args.compare:
        compare_sealed(rows)
        return
    if args.model:
        single = next((r for r in rows if r["model"] == args.model), None)
        if single is None:
            parser.error("未找到模型 " + args.model)
        print(json.dumps(single, ensure_ascii=False, indent=2))
        return
    if args.winners:
        winners = [r for r in rows if r["confirmation_wins"] == 3]
        roster = {r[k] for r in winners for k in ("model", *ROLES)}
        rows = [r for r in rows if r["model"] in roster]
    writer = csv.DictWriter(sys.stdout, fieldnames=rows[0].keys(), lineterminator="\n")
    writer.writeheader()
    for row in sorted(rows, key=lambda r: (r["family"] != "tide", r["model"])):
        writer.writerow({k: json.dumps(v, separators=(",", ":"), ensure_ascii=False) if isinstance(v, (dict, list))
                         else v for k, v in row.items()})


if __name__ == "__main__":
    main()
