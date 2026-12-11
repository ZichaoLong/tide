#!/usr/bin/env python3
"""Freeze the R4 candidate registry, comparison pools, budgets and first workload."""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
import sys
import tarfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pilotlab.catalog3 import control_parameter_counts, exact_parameter_counts, model_key
from pilotlab.r4_campaign import MI, digest, initial_tasks, seeded, write


def candidates():
    with tarfile.open(ROOT / "docs/evidence/r3-c945-frozen-review.tar.gz") as archive:
        previous = json.load(archive.extractfile("campaign/campaign/model-manifest.json"))["models"]
    with (ROOT / "docs/reports/r3-stage-b-subjects.csv").open() as f:
        evidence = {r["subject"]: r for r in csv.DictReader(f)}
    rows = {}
    models = {}
    keys = set()

    def register(key, spec, source, p, active=None, **extra):
        identity = model_key(spec) if source != "R3" else extra.pop("historical_key")
        if spec["family"] == "moe":
            identity = digest([identity, spec.get("router_gate", "selected-softmax")])
        if identity in keys:
            return False
        keys.add(identity)
        models[key] = spec
        family = spec["family"]
        width = spec.get("d") or spec["config"]["d"]
        rows[key] = dict(
            family=family,
            width=width,
            backbone=int(p),
            full_parameters=int(p) + 8192 * width,
            structural_active=active,
            source=source,
            identity=identity,
            model_sha256=digest(spec),
            **extra,
        )
        return True

    for old in previous:
        key = old["id"]
        spec = old["model"]
        family = spec["family"]
        if family == "tide":
            ev = evidence[key]
            p = int(ev["backbone_total"])
            active = None
            aux = dict(
                historical_active=float(ev["a3_mean_active_backbone"]),
                old_wins=int(ev["confirmation_wins"]),
                topology=old["group"],
                historical_ratio=float(ev["a3_active_ratio"]),
            )
        else:
            counts = control_parameter_counts(spec)
            p = counts["backbone_total_parameters"]
            active = counts["mean_active_backbone_parameters"]
            aux = {}
            if family == "moe":
                spec = dict(
                    spec, router_gate="legacy-selected-softmax" if spec["top_k"] == 1 else "selected-softmax"
                )
                aux["legacy_top1"] = spec["top_k"] == 1
        if not register(key, spec, "R3", p, active, historical_key=old["model_key"], **aux):
            raise ValueError("duplicate archived identity " + key)

    dense = [(128, 16, 432), (128, 8, 640)]
    for layer, ratio in ((2, 2), (4, 4), (8, 2), (12, 4), (4, 2), (8, 4), (2, 4), (12, 2), (6, 3), (16, 3)):
        dense += [(d, layer, d * ratio) for d in (128, 192, 256, 384, 512)]
    new_dense = 0
    for d, layer, hidden in dense:
        s = dict(family="transformer", d=d, heads=d // 32, layers=layer, ffn_width=hidden, window=128)
        key = f"dense-d{d}-l{layer}-f{hidden}"
        count = control_parameter_counts(s)
        if register(
            key, s, "new-dense", count["backbone_total_parameters"], count["mean_active_backbone_parameters"]
        ):
            new_dense += 1
        if new_dense == 48:
            break
    for d in (128, 192, 256, 384):
        for layers in (2, 4, 8, 12):
            for e, k in ((4, 1), (8, 1), (8, 2), (16, 2)):
                s = dict(
                    family="moe",
                    d=d,
                    heads=d // 32,
                    layers=layers,
                    ffn_width=2 * d,
                    window=128,
                    experts=e,
                    top_k=k,
                    router_gate="full-softmax-selected" if k == 1 else "selected-softmax",
                )
                c = control_parameter_counts(s)
                register(
                    f"moe-d{d}-l{layers}-e{e}-k{k}",
                    s,
                    "new-moe",
                    c["backbone_total_parameters"],
                    c["mean_active_backbone_parameters"],
                )
    for topo in ("lattice", "timed"):
        for width in (64, 128, 192, 256):
            for n in (8, 16, 32, 64):
                for budget_mode, k in (("fixed", 1), ("growing", n // 4)):
                    p = None
                    for rewired in (False, True):
                        graph = (
                            dict(kind="lattice", n=n, depth=2)
                            if topo == "lattice"
                            else dict(
                                kind="multiscale",
                                n=n,
                                profile="compact-5-dd4",
                                timing="timed",
                                hubs=2,
                                partition="mixed",
                                period=6,
                                probes=[1, 1, 1],
                            )
                        )
                        if rewired:
                            graph["rewire_seed"] = 1931
                        config = dict(
                            topology=graph,
                            d=width,
                            memory="S" if topo == "lattice" else "X",
                            allocation="quad",
                            aggregation="source_residual",
                            sharing="region_shared",
                            ffn_width=2 * width,
                            budget=k,
                        )
                        spec = dict(family="tide", config=config)
                        if topo == "timed":
                            spec["readout_policy"] = "timed_last_nonempty_tick_in_period_v1"
                        local = "rewired" if rewired else "local"
                        key = f"scale-{topo}-{local}-d{width}-n{n}-{budget_mode}"
                        # Rewiring and activation budgets preserve the parameter ownership in these templates.
                        if p is None:
                            p = exact_parameter_counts(spec)["backbone_total_parameters"]
                        register(
                            key,
                            spec,
                            "new-tide",
                            p,
                            topology=topo,
                            locality=local,
                            n=n,
                            budget_mode=budget_mode,
                            k=k,
                            memory=config["memory"],
                        )
    totals = Counter(r["source"] for r in rows.values())
    if totals != {"R3": 466, "new-tide": 128, "new-dense": 48, "new-moe": 64}:
        raise ValueError(f"candidate identity count: {totals}")
    return rows, models


def diverse(keys, rows, limit, salt):
    """Deterministic round-robin across shapes rather than cherry-picking R3 quality."""
    groups = {}
    for k in sorted(keys, key=lambda s: seeded(salt, s)):
        r = rows[k]
        groups.setdefault((r["width"], r.get("topology", "")), []).append(k)
    groups = sorted(groups.values(), key=lambda g: seeded(salt, g[0]))
    out = []
    while groups and len(out) < limit:
        for g in groups:
            if g and len(out) < limit:
                out.append(g.pop())
        groups = [g for g in groups if g]
    return out


def register_design(rows, models):
    bins = {}
    tied = {}
    cross = []
    common = ["tide", "transformer", "moe"]
    # Broad, disjoint backbone bands. Publish the exact P and A for all contestants.
    edges = [0, 3_000_000, 8_000_000, 20_000_000, 10**18]
    for i, (lo, hi) in enumerate(zip(edges, edges[1:])):
        for family in common:
            available = [
                k
                for k, r in rows.items()
                if lo <= r["backbone"] < hi
                and r["family"] == family
                and (family == "tide" or r["source"].startswith("new-"))
            ]
            # In a narrow low budget the original candidates are also eligible; keep top-1 legacy out of tuning.
            if len(available) < 4:
                available += [
                    k
                    for k, r in rows.items()
                    if k not in available
                    and lo <= r["backbone"] < hi
                    and r["family"] == family
                    and models[k].get("router_gate") != "legacy-selected-softmax"
                ]
            chosen = diverse(available, rows, 4, f"budget-{i}-{family}")
            if len(chosen) != 4:
                raise ValueError(f"budget {i}/{family} only {len(chosen)} eligible candidates")
            bins[f"b{i}-{family}"] = chosen
    for family in common:
        if family == "tide":
            # Include an old winner, an old loss, low activity and a scaling model.
            pools = [
                [k for k, r in rows.items() if r.get("old_wins") == 3],
                [k for k, r in rows.items() if r.get("old_wins") == 0],
                [k for k, r in rows.items() if r.get("historical_ratio", 1) < 0.5],
                [k for k, r in rows.items() if r["source"] == "new-tide"],
            ]
            for i, pool in enumerate(pools):
                cross += diverse([k for k in pool if k not in cross], rows, 1, "cross-tide-" + str(i))
        else:
            cross += diverse(
                [
                    k
                    for k, r in rows.items()
                    if r["family"] == family and models[k].get("router_gate") != "legacy-selected-softmax"
                ],
                rows,
                4,
                "cross-" + family,
            )
    old = [k for k, r in rows.items() if r["family"] == "tide" and r["source"] == "R3"]
    # Pre-registered candidates may start as soon as their own new-data activity is available.
    anchor_pools = [
        sorted([k for k in old if rows[k]["old_wins"] == 3], key=lambda k: (rows[k]["historical_ratio"], k)),
        sorted(
            [k for k in old if rows[k]["topology"] == "multiscale_timed" and rows[k]["width"] == 256],
            key=lambda k: ("mixed9" not in k, k),
        ),
        *[
            diverse([k for k in old if rows[k]["topology"] == topo], rows, 10, "anchor-" + topo)
            for topo in ("fc", "lattice", "exchange", "multiscale_settle")
        ],
        sorted(old, key=lambda k: (rows[k]["historical_ratio"], k)),
        diverse([k for k in old if rows[k]["old_wins"] == 0], rows, 12, "anchor-loss"),
    ]
    anchors = []
    for pool in anchor_pools:
        anchors.append(next(k for k in pool if k not in anchors))
    remaining = [k for k in old if k not in anchors]
    # Physically disjoint candidate pools make decisions local to their dependencies.
    for i, (name, grp) in enumerate(
        (
            ("low-activity", sorted(remaining, key=lambda k: (rows[k]["historical_ratio"], k))),
            (
                "old-loss",
                diverse([k for k in remaining if rows[k]["old_wins"] == 0], rows, 16, "reserve-loss"),
            ),
            ("ordinary-a", diverse(remaining, rows, 16, "ordinary-a")),
            ("ordinary-b", diverse(remaining, rows, 16, "ordinary-b")),
        )
    ):
        tied["reserve-" + name] = [
            next(k for k in grp if k not in anchors and all(k not in v for v in tied.values()))
        ]
    fixed = {f"anchor-{i+1}": [k] for i, k in enumerate(anchors)}
    fixed.update(tied)
    for locality in ("local", "rewired"):
        for mode in ("fixed", "growing"):
            fixed[f"scale-{locality}-{mode}"] = [
                f"scale-timed-{locality}-d128-n{n}-{mode}" for n in (8, 16, 32, 64)
            ]
    fixed_ids = {k for group in fixed.values() for k in group}
    ordered = sorted(
        (k for k in remaining if k not in fixed_ids), key=lambda k: seeded("development-choice", k)
    )
    dev_pools = [ordered[i::4] for i in range(4)]
    return dict(
        budget_edges=edges,
        bins=bins,
        crossover=cross,
        bridge=cross,
        fixed_groups=fixed,
        development_pools=dev_pools,
        core=[
            "anchor-1",
            "anchor-2",
            "scale-local-fixed",
            "scale-rewired-fixed",
            *[f"best-b{i}" for i in range(4)],
        ],
    )


def prepare(out):
    models_file = out / "models.json"
    research_file = out / "research.json"
    if any(p.exists() for p in (models_file, research_file)):
        raise FileExistsError("research output already exists")
    rows, models = candidates()
    design = register_design(rows, models)
    datasets = {
        k: json.loads((out / "data" / k / "manifest.json").read_text())["dataset_id"]
        for k in ("fineweb", "wikitext")
    }
    plan = dict(
        schema="tide.r4.research.v1",
        rows=rows,
        design=design,
        datasets=datasets,
        model_table_sha256=digest(models),
        stages={
            "probe": 6144,
            "restore": 8192,
            "exploration24": 24 * MI,
            "tune4": 4 * MI,
            "tune24": 24 * MI,
            "batch12": 12 * MI,
            "batch48": 48 * MI,
            "bridge12": 12 * MI,
            "long96": 96 * MI,
            "continue128": 128 * MI,
            "formal96": 96 * MI,
            "formal128": 128 * MI,
        },
        default_update_tokens=2048,
        sequence_length=128,
        training_backend="npu",
        eval_tokens=16384,
        confirmation_tokens=131072,
        rates=[0.00015, 0.0003, 0.0006],
        default_lr=0.0003,
        dev_seeds=[2026121101, 2026121102],
        exploration_seed=2026121100,
        formal_seeds=[2026121111, 2026121112, 2026121113],
        data_seed=62001,
        scope="one site, whole training groups, immutable corpus and implementation",
        matching={"parameter_relative": 0.1, "ratio_absolute": 0.02},
        limits={
            "broad_candidates": 706,
            "tuned_groups": 12,
            "long_groups": 24,
            "formal_groups": 8,
            "maximum_tracks_per_group": 4,
            "max_research_loss_tokens": 46080 * MI,
        },
        physical_policy={
            "threads_per_rank": 2,
            "ram_mib_per_rank": 6144,
            "initial_hbm": "whole",
            "shared_workers_max": 2,
            "shared_duration_limit_s": 3600,
            "shared_min_distinct_receipts": 2,
        },
        independent_endpoint_rule="three registered new seeds; all roles; paired document-group confidence intervals at each endpoint",
        resource_timing="declared priors at admission; update matching variant costs from accepted station observations",
        bridge_scope="WikiText R3 tokenizer and article holdouts with de-duplicated documents and R4 common recipe",
    )
    plan["batch"] = "tide-r4-" + digest(plan)[:12]
    write(models_file, models)
    write(research_file, plan)
    with (out / "candidates.csv").open("w", newline="") as f:
        fields = [
            "id",
            "source",
            "family",
            "width",
            "backbone",
            "full_parameters",
            "topology",
            "locality",
            "n",
            "budget_mode",
            "old_wins",
            "historical_ratio",
        ]
        csvout = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore", lineterminator="\n")
        csvout.writeheader()
        for k, r in rows.items():
            csvout.writerow(dict(id=k, **r))
    return plan


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inputs", required=True, type=Path)
    p.add_argument("--spec", required=True, type=Path)
    a = p.parse_args()
    plan = prepare(a.inputs)
    tasks = initial_tasks(plan)
    write(
        a.spec,
        dict(
            schema="runq.workload.v1",
            rolling=True,
            id=plan["batch"],
            tasks=tasks,
            borrow_min_seconds=1800,
            lease_seconds=120,
            admission_seconds=180,
            io_slots=4,
        ),
    )
    print(plan["batch"], len(plan["rows"]), "unique models,", len(tasks), "first admissions")


if __name__ == "__main__":
    main()
