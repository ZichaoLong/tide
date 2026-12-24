"""Generate offline research tables from a checked R5 compact return."""

import argparse
from collections import defaultdict
import csv
import json
import math
from pathlib import Path
from statistics import mean
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pilotlab.r4_campaign import digest, task
from scripts.r5_return import read
from scripts.r4_decisions import match_score
from scripts.remote_site.r5_groups import names_for, validate_point
from scripts.r5_scheduling import scheduling_tables, summary


def sampling_pairs(plan, packet):
    """Compare only accepted measurements from the exact registered training tracks."""
    spec = plan["design"].get("sampling")
    if not spec:
        return []
    tracks = {}
    for k, item in packet["tasks"].items():
        member = packet["members"][k]
        c = member["case"]
        if member["stage"] != "batch96" or "sampling_arm" not in c or member["control"] == "withdrawn":
            continue
        name, seed, arm = c["model_id"], c["seed"], c["sampling_arm"]
        declared = task(plan, "batch96", name, seed=seed, update=spec["update_tokens"], sampling_arm=arm)
        if (name not in plan["design"]["crossover"] or seed not in spec["seeds"]
                or declared["id"] != k or declared["metadata"]["r4"]["case"] != c
                or member["state"] != "accepted" or item["tokens"] != c["target_tokens"]
                or item["optimizer_steps"] != spec["expected"][arm]["updates"]
                or item["usage"].get("training_stream") != c["training_stream"]
                or item["work"].get("document_batches") != spec["expected"][arm]):
            raise ValueError("sampling recipe or exposure changed " + k)
        points = tracks.setdefault((name, seed), {}).setdefault(arm, {})
        ev = item["evaluation"]
        for kind, at, step, targets, split, coverage, nll in [
            ("endpoint", item["tokens"], item["optimizer_steps"], ev["tokens"], ev["split"],
             ev["coverage_sha256"], ev["nll"]),
            *(("curve", p["at"], p["step"], p["tokens"], p["split"], p["coverage"], p["nll"])
              for p in item["work"].get("quality_curve", [])),
        ]:
            expected = c["evaluation_tokens"] if kind == "endpoint" else min(16384, c["evaluation_tokens"])
            if (split != "selection" or targets != expected or not coverage or not math.isfinite(nll)
                    or step * c["update_tokens"] != at or not 0 < at <= item["tokens"]
                    or (kind, at) in points):
                raise ValueError("invalid sampling measurement " + k)
            points[kind, at] = (coverage, targets, step, nll)
    for k,m in packet["members"].items():
        c = m.get("case", {})
        if (m["stage"] != "batch96" or "sampling_arm" not in c or m["control"] == "withdrawn"
                or not m.get("milestones")):
            continue
        model, seed, arm = c["model_id"], c["seed"], c["sampling_arm"]
        declared = task(plan, "batch96", model, seed=seed, update=spec["update_tokens"], sampling_arm=arm)
        if (model not in plan["design"]["crossover"] or seed not in spec["seeds"]
                or declared["id"] != k or declared["metadata"]["r4"]["case"] != c):
            raise ValueError("sampling milestone recipe changed " + k)
        points = tracks.setdefault((model, seed), {}).setdefault(arm, {})
        for p in m["milestones"]:
            validate_point(p, c, m["generation"])
            value = (p["coverage"],p["tokens"],p["step"],p["nll"])
            if points.setdefault(("curve",p["at"]),value) != value:
                raise ValueError("accepted curve and milestone differ")
    comparisons = []
    for (model, seed), arms in sorted(tracks.items()):
        base = arms.get("sequential", {})
        for arm in ("mix1", "mix4"):
            alt = arms.get(arm, {})
            for kind, at in sorted(base.keys() & alt.keys()):
                left, right = base[kind, at], alt[kind, at]
                if left[:3] != right[:3]:
                    raise ValueError("sampling evaluation coverage differs")
                comparisons.append(dict(
                    model=model, seed=seed, sampling_arm=arm, measurement=kind, trained_tokens=at,
                    optimizer_steps=left[2], selection_targets=left[1], sequential_nll=left[3],
                    interleaved_nll=right[3], delta=right[3]-left[3],
                ))
    return comparisons


def tables(plan, packet):
    if packet["batch"] != plan["batch"]:
        raise ValueError("the supplied plan belongs to another study")
    rows = []
    curves = []
    intervals = []
    capacity = []
    sets = packet.get("worksets", {})
    models = plan["rows"]
    if any(m["group"] == "J" for m in packet["members"].values()):
        from scripts.r5_appendix import FROZEN, SAMPLE24
        registry = json.loads((FROZEN / "j-study.json").read_bytes())
        if registry["cases"].keys() & packet["members"].keys():
            if (packet["policies"][:1] != [registry["step"]]
                    or any(packet[k] != registry[k] for k in ("batch", "baseline", "site"))):
                raise ValueError("registered J policy differs")
            models = {**models, **registry["models"]}
            if not packet.get("partial") and registry["cases"].keys() - packet["members"].keys():
                raise ValueError("the cumulative return lost registered J tasks")
            for key, m in packet["members"].items():
                c = m["case"]
                if key not in registry["cases"] and c["model_id"] not in registry["models"]:
                    continue
                if registry["cases"].get(key) != digest(c) or m["group"] != "J":
                    raise ValueError("J case differs from registered policy " + key)
                result = packet["tasks"].get(key)
                if result and "sampling_arm" in c:
                    orders = SAMPLE24 if m["stage"] == "exploration24" else plan["design"]["sampling"]["expected"]
                    if (result["work"].get("document_batches") != orders[c["sampling_arm"]]
                            or result["usage"].get("training_stream") != c["training_stream"]):
                        raise ValueError("J exposure differs " + key)
    labels = {k: sorted(names_for(k, m, sets)) if sets else [] for k,m in packet["members"].items()}
    memberships = [
        dict(workset=label, task=k, model=m["case"]["model_id"], stage=m["stage"],
             group=m["group"], state=m["state"], control=m["control"])
        for k,m in sorted(packet["members"].items()) for label in labels[k]
    ]
    selections = [
        dict(decision=key, status=rec["status"], criterion=rec["details"]["criterion"],
             missing=json.dumps(rec["details"].get("missing_roles", [])), **winner)
        for key,rec in packet["decisions"].items() if rec.get("kind")=="appendix"
        for winner in rec["members"] or [{}]
    ]
    for k, member in packet["members"].items():
        for event in member.get("capacity_failures", []):
            capacity.append(dict(task=k, model=member["case"]["model_id"], stage=member["stage"],
                                 state=member["state"], **event))
    group = defaultdict(list)
    for k, item in sorted(packet["tasks"].items()):
        entry = packet["members"][k]
        c = entry["case"]
        name = c["model_id"]
        facts = packet["models"][name]
        model = models.get(name)
        if not model:
            if digest(c["model"]) != facts["model_sha256"]:
                raise ValueError("appendix model drift " + name)
            spec = c["model"]
            widths = (facts.get("graph") or {}).get("widths")
            model = dict(width=spec.get("d", spec.get("config", {}).get("d")),
                         layers=spec.get("layers", len(widths) if widths else None))
        else:
            if model["model_sha256"] != facts["model_sha256"] or model["backbone"] != facts["p"]:
                raise ValueError("frozen model differs " + name)
            if model.get("graph"):
                for h in ("edges_sha256", "degree_sha256"):
                    if facts["graph"][h] != model["graph"][h]:
                        raise ValueError("measured graph differs " + name)
        ev = item["evaluation"]
        a = item["activity"]
        if item["dataset_id"] != plan["datasets"][c["corpus"]]:
            raise ValueError("dataset differs")
        if (
            not math.isclose(sum(g[2] for g in item["groups"]), ev["nll_sum"], rel_tol=1e-8)
            or sum(g[1] for g in item["groups"]) != ev["tokens"]
        ):
            raise ValueError("document totals differ")
        usage = item["usage"]
        profile = usage.get("execution_profile") or {}
        segments = [s for s in usage.get("execution_segments", []) if s["key"][0] == k]
        for s in segments:
            _, gen, variant, rows_limit = s["key"]
            trial = usage["row_trials"][s["trial"]]
            intervals.append(dict(task=k, model=name, stage=entry["stage"], generation=gen, variant=variant,
                                  chip=trial.get("chip"), capacity_mib=trial.get("capacity_mib"),
                                  ranks=s["world"], start=s["start"], tokens=s["tokens"], updates=s["updates"],
                                  seconds=s["seconds"], tokens_per_second=s["tokens"]/s["seconds"],
                                  tier=s["profile"]["tier"], mode=s["profile"]["mode"], tile=s["profile"]["tile"],
                                  rows_limit=rows_limit, actual_max_rows=s["max_rows"], selected=trial["selected"],
                                  trial_rates=json.dumps(trial["samples"]), divisor8=s["divisor8"],
                                  divisor16=s["divisor16"]))
        w = item["work"]
        batches = w.get("document_batches")
        ticks = w.get("physical_forward_counts") or {}
        slots = ticks.get("candidate_slots", 0)
        row = dict(
            task=k,
            group=entry["group"],
            worksets=",".join(labels[k]),
            partial=bool(packet.get("partial")),
            stage=entry["stage"],
            status=entry["control"],
            model=name,
            family=facts["family"],
            width=model.get("width"),
            layers=model.get("layers"),
            seed=c["seed"],
            lr=c["lr"],
            update_tokens=c["update_tokens"],
            sampling_arm=c.get("sampling_arm"),
            training_stream=usage.get("training_stream"),
            documents_per_update=batches["documents"] / batches["updates"] if batches else None,
            single_document_fraction=batches["single"] / batches["updates"] if batches else None,
            dominant_document_fraction=batches["dominant_tokens"] / batches["tokens"] if batches else None,
            context=c["sequence_length"],
            optimizer_steps=item["optimizer_steps"],
            ranks=usage.get("world"),
            capacity_tier=profile.get("tier"),
            capacity_failures=len(entry.get("capacity_failures", [])),
            scaled_steps=sum(s["scaled_steps"] for s in segments),
            eval_rows=usage.get("evaluation_rows"),
            eval_retries=max((r.get("eval_oom_retries", 0) for r in item["ranks_work"]), default=0),
            chip_hours_segment=sum(s["seconds"] * s["world"] for s in segments) / 3600
                if profile and usage["backend"] == "npu" else None,
            trained_tokens=item["tokens"],
            corpus=c["corpus"],
            split=ev["split"],
            targets=ev["tokens"],
            nll=ev["nll"],
            p=facts["p"],
            a=a["active_backbone_parameters"],
            ratio=a["active_ratio"],
            full_fraction=ticks.get("full", 0) / slots if slots else None,
            chip_hours_cumulative=usage["chip_seconds"] / 3600,
            reserved_mib=max((r["hbm"]["reserved_mib"] or 0 for r in item["ranks_work"]), default=0)
            or None,
        )
        for label, components in (("p", model.get("parameters", {})), ("a", a.get("by_category", {}))):
            row.update({label + "_" + role: v for role, v in components.items() if role != "vocabulary"})
        row.update(
            {
                "change_" + mode: v
                for mode, v in (w.get("interventions") or {}).get("nll_change", {}).items()
            }
        )
        rows.append(row)
        for point in w.get("quality_curve", []):
            if c["start_tokens"] < point["at"] <= c["target_tokens"]:
                curves.append(dict(task=k, model=name, seed=c["seed"], stage=entry["stage"], lr=c["lr"],
                                   update_tokens=c["update_tokens"], sampling_arm=c.get("sampling_arm"),
                                   training_stream=usage.get("training_stream"), **point))
        if entry["control"] != "withdrawn" and entry["stage"] in (
            "exploration24",
            "formal96",
            "confirmation",
        ):
            key = (
                entry["stage"],
                ev["coverage_sha256"],
                item["dataset_id"],
                ev["split"],
                c["target_tokens"],
                c["lr"],
                c["seed"],
                c["update_tokens"],
                c["sequence_length"],
                c["warmup_tokens"],
                c["precision"],
                c.get("training_stream"),
            )
            group[key].append(row)
    matches = []
    for pool in group.values():
        for primary in pool:
            if primary["family"] != "tide":
                continue
            for role in ("dense_P", "dense_A", "moe_joint"):
                family = "moe" if role == "moe_joint" else "transformer"
                controls = "J" if primary["group"] == "J" else "A"
                others = [o for o in pool if o["family"] == family and o["group"] == controls]
                eligible = [(match_score(primary, o, role, plan["matching"]), o) for o in others]
                eligible = sorted(
                    [(score, o) for score, o in eligible if score is not None],
                    key=lambda item: (item[0], item[1]["model"]),
                )
                pair = dict(
                    stage=primary["stage"],
                    seed=primary["seed"],
                    lr=primary["lr"],
                    sampling_arm=primary["sampling_arm"],
                    primary=primary["model"],
                    role=role,
                    possible=len(others),
                    eligible=len(eligible),
                )
                if eligible:
                    best = eligible[0][1]
                    pair.update(
                        other=best["model"],
                        delta=primary["nll"] - best["nll"],
                        same_width=primary["width"] == best["width"],
                        dp=best["p"] / primary["p"] - 1,
                        da=best["a"] / primary["a"] - 1,
                        dr=best["ratio"] - primary["ratio"],
                    )
                matches.append(pair)
    # Frozen confirmation decisions and exploratory rematching are separate outputs.
    confirmed = []
    formal = {
        (r["model"], r["seed"]): r
        for r in rows
        if r["stage"] == "confirmation" and r["status"] != "withdrawn"
    }
    for key, decision in packet["decisions"].items():
        if key not in plan["design"]["core"] or not decision["members"]:
            continue
        # If the anchor was withdrawn, never promote a surviving control.
        if key.startswith("match-"):
            primary = plan["design"]["match"]["panel-" + key[-1]]
        else:
            primary = plan["design"]["fixed_groups"][key][0]
        for member in decision["members"]:
            other = member["model"]
            if other == primary:
                continue
            differences = []
            for seed in plan["formal_seeds"]:
                l, r = formal.get((primary, seed)), formal.get((other, seed))
                if not l or not r:
                    continue
                left, right = (packet["tasks"][row["task"]] for row in (l, r))
                if left["evaluation"]["coverage_sha256"] != right["evaluation"]["coverage_sha256"]:
                    raise ValueError("confirmation coverage differs")
                differences.append(l["nll"] - r["nll"])
            valid = decision["status"] == "qualified" and len(differences) == len(plan["formal_seeds"])
            confirmed.append(
                dict(
                    panel=key,
                    primary=primary,
                    other=other,
                    role=member["role"],
                    registered_complete=valid,
                    seeds=len(differences),
                    mean_delta=mean(differences) if valid else None,
                    paired_deltas=json.dumps(differences),
                    missing_roles=json.dumps(decision["details"].get("missing_roles", [])),
                )
            )
    previews = [
        dict(task=k, model=m["case"]["model_id"], generation=m["generation"], stage=m["stage"],
             seed=m["case"]["seed"], lr=m["case"]["lr"], update_tokens=m["case"]["update_tokens"],
             sampling_arm=m["case"].get("sampling_arm"), training_stream=m["case"].get("training_stream"),
             **point)
        for k, m in packet["members"].items()
        if m["state"] == "running"
        for point in m.get("provisional_curve", [])
        if point["at"] > m["case"]["start_tokens"] and not any(
            t["at"] == point["at"] for t in m.get("milestones", []))
    ]
    committed = []
    for k,m in packet["members"].items():
        for p in m.get("milestones", []):
            c = m["case"]
            validate_point(p, c, m["generation"])
            committed.append(dict(task=k, model=c["model_id"], seed=c["seed"], stage=m["stage"], lr=c["lr"],
                             sampling_arm=c.get("sampling_arm"),
                             state=m["state"], update_tokens=c["update_tokens"], **p))
    return dict(
        **scheduling_tables(packet),
        committed_curves=committed,
        sampling_pairs=sampling_pairs(plan, packet),
        workset_members=memberships,
        appendix_selections=selections,
        execution_segments=intervals,
        capacity_failures=capacity,
        provisional_curves=previews,
        endpoints=rows,
        selection_curves=curves,
        descriptive_matches=matches,
        registered_panels=confirmed,
    )


def report(plan, packet, out):
    results = tables(plan, packet)
    out.mkdir(parents=True, exist_ok=False)
    if packet.get("partial"):
        print("分组小表。统计只覆盖带回的成员，跨组比较与裁决可能不全。")
    (out / "scope.json").write_text(json.dumps(dict(batch=packet["batch"], partial=bool(packet.get("partial")),
                                    slices=packet.get("slices",[]),worksets=packet.get("worksets",{})),
                                    ensure_ascii=False,indent=2)+"\n", encoding="utf-8")
    diagnostic = summary(results)
    (out / "调度摘要.txt").write_text(diagnostic+"\n", encoding="utf-8")
    print(diagnostic)
    for table, rows in results.items():
        with (out / (table + ".csv")).open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
            writer.writeheader()
            writer.writerows(rows)
        print(table, len(rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("snapshot", type=Path)
    p.add_argument("--research", type=Path, default=ROOT / "docs/evidence/r5/research.json")
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    report(json.loads(a.research.read_bytes()), read(a.snapshot), a.output)
