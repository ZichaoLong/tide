"""Freeze the local eight-device window from the audited R3 v5 specifications."""

import argparse
import json
import math
import os
import tempfile
from collections import Counter
from pathlib import Path

from r3_efs.assets import read, sha

V5 = "81b104e1b651d7900c06124b8ad16c987a9239838b2a44d5b376eb36bf02d37f"
TASKS = "d568dda783be7571a29483aa8ff5c890f86f9e1492991c05c4d52e92fa51019c"
D256K = "multiscale_timed-d256-k-mixed9-fa94f99487"
K8 = "low-activity-multiscale_timed-mixed-n16-d128-k8-c75f97de35"
DEEP = "multiscale_timed-d256-x_reverse-mixed9-e7d7132220"
UPGRADE = "multiscale_timed-d128-x_reverse-mixed9-99820c3100"
MI, EVAL, SCREEN, ANCHOR = 1 << 20, 16384, 1179648, 1966080
IMAGE = "sha256:4a0866e8bc122e68c86efd2098638830fad9f056912b5a4446b3c86ea112cdfb"


def immutable(path, body):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != body:
            raise FileExistsError(f"frozen content differs: {path}")
        return
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as out:
        tmp = Path(out.name)
    try:
        tmp.write_bytes(body)
        try:
            os.link(tmp, path)
        except FileExistsError:
            if path.read_bytes() != body:
                raise
    finally:
        tmp.unlink(missing_ok=True)


def wire(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def ready_prefix(spec, data, binding, index):
    name = f"s{index}-prefix"
    shape = spec["cases"].get(name)
    if not shape:
        parent = spec["parents"][str(spec["seed_order"][index])]
        if parent["tokens"] != MI:
            raise ValueError(f"{binding} lacks mature seed {index}")
        return MI, [parent["sha256"]]
    endpoint = data["endpoints"].get(binding, {}).get(f"{name}@{MI}")
    if endpoint:
        e = endpoint["endpoint"]
        if e["tokens"] != MI or e["seed"] != spec["seed_order"][index] or e["world"] != 1:
            raise ValueError("invalid frozen prefix")
        return MI, [r["sha256"] for r in e["checkpoints"]]
    paused = data["paused"].get(f"{binding}/{name}")
    if paused:
        if not shape["start"] <= paused["tokens"] < MI:
            raise ValueError("invalid frozen prefix pause")
        return paused["tokens"], [r["sha256"] for r in paused["ranks"]]
    return shape["start"], [shape["parent"]["sha256"]] if shape.get("parent") else []


def reservations(case, model, resources, observed):
    """Use per-rank peaks for the local batch size; an unmeasured extrapolation is an admission request."""
    batch, ranks = case["batch"], case["ranks"]
    local = batch // ranks
    if local * ranks != batch:
        raise ValueError("indivisible global batch")
    peaks = dict(observed)
    for count, value in resources.get("npu_peak_bytes_by_batch", {}).items():
        if value > 0 and resources.get("device_by_batch", {}).get(count, "").startswith("npu"):
            peaks[int(count)] = max(peaks.get(int(count), 0), value / 2**20)
    frozen = case["hbm_mib"]
    request = frozen
    basis = "frozen case"
    if peaks:
        ref = min(peaks, key=lambda count: (abs(math.log(count / local)), -count))
        # Equal/smaller shapes may retain fixed model memory. An extrapolation
        # can exceed real available memory; the exclusive trial records that outcome.
        measured = peaks[ref]
        estimate = math.ceil(measured * max(1, local / ref) * 1.20 / 1024) * 1024
        if local > ref:
            estimate = max(math.ceil(measured * 1.2 / 1024) * 1024, min(60 * 1024, estimate))
        request = max(request, estimate)
        basis = f"same model, {ref} rows/rank observed {measured:.0f} MiB; {'matched' if ref == local else 'estimated'}"
    if model == K8:
        request = max(request, (48 if local >= 4 else 24) * 1024)
        basis += "; K8 multi-rank trial floor"
    elif local >= 4 and ranks > 1 and not peaks:
        request = max(request, (48 if local >= 8 else 32) * 1024)
        basis += "; unmeasured multi-rank trial"
    ram = max(
        [
            case["ram_mib"],
            *(math.ceil(1.2 * v / 2**20) for v in resources.get("rss_peak_bytes_by_batch", {}).values()),
        ]
    )
    return dict(
        threads_per_rank=case["threads"],
        ram_mib_per_rank=ram,
        hbm_mib_per_rank=request,
        hbm_basis=basis,
        chip_mode="exclusive",
    )


def freeze(release, catalog_path):
    if sha(release / "release.json") != V5 or sha(catalog_path) != TASKS:
        raise ValueError("unexpected source release or scenario table")
    catalog = read(catalog_path)
    release_files = read(release / "release.json")["files"]

    def checked(name):
        p = release / name
        if sha(p) != release_files[name]["sha256"]:
            raise ValueError(f"changed source: {name}")
        return read(p)

    study = checked("study.json")
    budgets = checked("planning-rates.json")
    resources = checked("campaign/campaign/model-resources.json")
    matches = checked("campaign/campaign/control-catalog.json")["matches"]
    objects = checked("objects.json")
    chosen = sorted(
        (
            t
            for t in catalog
            if t["stage"] == "new_b" and t["scenario_selected"] and t["expected_seconds"] > 120 * 3600
        ),
        key=lambda t: -t["expected_seconds"],
    )
    if len({t["model"] for t in chosen}) != len(chosen) or len(chosen) != 25:
        raise ValueError("unexpected cohort")
    tails = {r["model"]: r["expected_seconds"] for r in chosen}
    controls = {
        m: sorted({r["control_id"] for r in matches if r["subject_id"] == m}) for m in (DEEP, UPGRADE)
    }
    main = list(tails)
    specs, bindings, peaks = {}, {}, {}
    for model in dict.fromkeys([*main, *controls[DEEP], *controls[UPGRADE]]):
        row = study["models"][model]
        b = row.get("development_binding", row["binding"])
        spec = checked(f"specs/{b}.json")
        if release_files[f"specs/{b}.json"]["sha256"] != b or spec["model"] != model:
            raise ValueError("development binding mismatch")
        if any((v["sequence_length"], v["stream_chunks"]) != (128, 4) for v in spec["tasks"].values()):
            raise ValueError("unexpected data geometry")
        specs[model], bindings[model] = spec, b
        observed = {}
        for result in budgets[model]["results"]:
            body = checked("audit/by-sha/" + result)
            hbm = body.get("device_memory", {}).get("npu_peak_reserved_bytes", 0)
            if body["model_id"] == model and body["device"].startswith("npu") and hbm:
                count = spec["original_batch"]
                observed[count] = max(observed.get(count, 0), hbm / 2**20)
        for group in study["endpoints"].values():
            for product in group.values():
                e = product["endpoint"]
                if e["model"] == model and e.get("peak_mib"):
                    count = e["batch"] // e["world"]
                    observed[count] = max(observed.get(count, 0), e["peak_mib"])
        peaks[model] = observed

    tasks, metadata = {}, []
    parent_inputs = set()
    for model in main:
        s = specs[model]
        seeds = [ready_prefix(s, study, bindings[model], i)[0] for i in (0, 1)]
        metadata.append(
            dict(
                model=model,
                formal_hours=tails[model] / 3600,
                seeds_at_tokens=seeds,
                seed=s["seed_order"][max(range(2), key=seeds.__getitem__)],
                recipes=[[s["original_batch"], 1], *s["candidates"]],
                probe_tokens=8 * 128 * max(b for b, _ in s["candidates"]),
            )
        )

    def add(model, index, mode, case_name, tier, priority, start, end, parents=(), deps=()):
        spec, b = specs[model], bindings[model]
        case = spec["cases"][case_name]
        name = f"{mode}-{b[:12]}-{case_name}"
        if name in tasks:
            return name
        measured = budgets[model]
        eval_tokens = 0 if mode == "anchor" else case["eval_tokens"]
        seconds = math.ceil((end - start) / measured["train_tps"] + eval_tokens / measured["eval_tps"])
        deps = list(deps)
        tasks[name] = dict(
            id=name,
            model=model,
            binding=b,
            seed=spec["seed_order"][index],
            mode=mode,
            case=case_name,
            tier=tier,
            optional=tier != "primary",
            priority=priority,
            start_tokens=start,
            target_tokens=end,
            eval_tokens=eval_tokens,
            batch=case["batch"],
            ranks=case["ranks"],
            **reservations(case, model, resources[model], peaks[model]),
            dependencies=deps,
            input_checkpoints=list(parents),
            expected_seconds=seconds,
            estimate_source=f"A3_{measured['backend']}",
            train_tps=measured["train_tps"],
            eval_tps=measured["eval_tps"],
        )
        for dep in deps:
            tasks[name][tasks[dep]["mode"] + "_job"] = dep
        parent_inputs.update(parents)
        return name

    def arms(model, index, mode, tier, priority):
        spec, b = specs[model], bindings[model]
        start, parents = ready_prefix(spec, study, b, index)
        deps = []
        if start < MI:
            # One prefix per seed is shared by every arm and tier.
            seq = {K8: 2 + index, DEEP: 4 + index}
            dep = add(
                model,
                index,
                "prefix",
                f"s{index}-prefix",
                tier,
                seq.get(model, priority - 1),
                start,
                MI,
                parents,
            )
            deps = [dep]
            parents = []
        recipes = sorted([(spec["original_batch"], 1), *map(tuple, spec["candidates"])], reverse=True)
        for offset, (batch, ranks) in enumerate(recipes):
            case = f"s{index}-g{batch}r{ranks}"
            end = SCREEN if mode == "screen" else MI + 8 * 128 * recipes[0][0]
            order = 1 if (model, index, mode, offset) == (D256K, 0, "probe", 0) else priority + offset
            task = add(model, index, mode, case, tier, order, MI, end, parents, deps)
            if mode == "screen" and model in (DEEP, UPGRADE):
                add(
                    model,
                    index,
                    "anchor",
                    case,
                    "anchor",
                    500 + priority + offset,
                    SCREEN,
                    ANCHOR,
                    deps=[task],
                )

    for number, item in enumerate(metadata):
        m = item["model"]
        index = specs[m]["seed_order"].index(item["seed"])
        if m != DEEP:
            arms(m, index, "probe", "primary", 55 + number * 4)
        if m in (D256K, K8):
            arms(m, 1 - index, "probe", "primary", 70 + number * 4)
    for priority, (model, tier) in enumerate(((DEEP, "primary"), (UPGRADE, "upgrade"))):
        for target in [model, *controls[model]]:
            for i in (0, 1):
                arms(target, i, "screen", tier, 20 + 180 * priority + 4 * i + (8 if target != model else 0))
    data = {h for h, r in objects.items() if "data" in r["roles"]}
    tasks = sorted(tasks.values(), key=lambda t: (t["priority"], t["id"]))
    selected = {t["id"]: t for t in tasks}
    if any(d not in selected for t in tasks for d in t["dependencies"]):
        raise ValueError("missing predecessor")
    return dict(
        schema="tide-r3-local-window/v1",
        source_release=V5,
        source_tasks_sha256=TASKS,
        production=read(release / "release.json")["production"],
        image_config=IMAGE,
        stop_condition="selected_tasks_terminal",
        planning_reference_hours=[48, 60],
        review_after_seconds=24 * 3600,
        devices=8,
        thresholds={
            str(h): sum(t["expected_seconds"] > h * 3600 for t in chosen) for h in (120, 144, 168, 240)
        },
        models=metadata,
        matched_controls=controls,
        objects={h: objects[h]["size"] for h in sorted(data | parent_inputs)},
        tasks=tasks,
    )


def replay(tasks, startup_seconds=300, speed=1.0):
    """Eight exclusive ranks on one host with all requested shapes fitting."""
    active, completed = {}, set()
    now, rank_seconds = 0.0, 0
    queue = sorted(tasks, key=lambda row: (row["priority"], row["id"]))
    while len(completed) < len(queue):
        free = 8 - sum(ranks for _, ranks in active.values())
        for row in queue:
            name = row["id"]
            if name in completed or name in active or row["ranks"] > free:
                continue
            if not set(row["dependencies"]) <= completed:
                continue
            duration = row["expected_seconds"] / speed + startup_seconds
            active[name] = (now + duration, row["ranks"])
            rank_seconds += row["ranks"] * duration
            free -= row["ranks"]
        if not active:
            raise ValueError("the frozen jobs cannot make progress on eight devices")
        now = min(finish for finish, _ in active.values())
        for name, (finish, _) in list(active.items()):
            if finish == now:
                completed.add(name)
                del active[name]
    return {"wall_hours": round(now / 3600, 2), "chip_hours": round(rank_seconds / 3600, 2)}


def summary(plan):
    tasks = plan["tasks"]
    tiers = {}
    for tier in ("primary", "upgrade", "anchor"):
        rows = [r for r in tasks if r["tier"] == tier]
        tiers[tier] = dict(
            tasks=len(rows),
            modes=dict(Counter(r["mode"] for r in rows)),
            chip_hours=round(sum(r["expected_seconds"] * r["ranks"] for r in rows) / 3600, 2),
        )
    return dict(
        thresholds=plan["thresholds"],
        stop_condition=plan["stop_condition"],
        planning_reference_hours=plan["planning_reference_hours"],
        models=len(plan["models"]),
        tiers=tiers,
        objects=len(plan["objects"]),
        object_bytes=sum(plan["objects"].values()),
        simulated={
            name: {
                str(speed): replay([r for r in tasks if r["tier"] in allowed], speed=speed)
                for speed in (0.8, 1.0, 1.2)
            }
            for name, allowed in (("primary", {"primary"}), ("with_upgrade", {"primary", "upgrade"}))
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", required=True, type=Path)
    parser.add_argument("--tasks", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    plan = freeze(args.release, args.tasks)
    immutable(args.output, wire(plan))
    print(json.dumps(summary(plan), indent=2))


if __name__ == "__main__":
    main()
