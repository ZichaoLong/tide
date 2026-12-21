"""Transfer measured R4 execution costs within an explicitly identified accelerator shape."""

from copy import deepcopy
import math
import json
from statistics import median


def observations(descriptor, state, result):
    case = descriptor["metadata"]["r4"]["case"]
    usage = result["resources"]
    samples = state.get("observations", [])
    actual = usage.get("microbatch_rows_per_rank", case["microbatch_rows"])
    profile = usage.get("execution_profile")
    if descriptor.get("capacity"):
        granted = next((v for v in descriptor["variants"] if v["id"] == state.get("variant")), None)
        if not granted or not profile or profile != json.loads(granted["env"]["TIDE_EXECUTION"]):
            return None
    elif actual != case["microbatch_rows"]:
        return None
    observed = [
        o
        for o in samples
        if o.get("coverage") == "complete"
        and o.get("phase") == "execution"
        and o.get("process_table_observed")
        and not o.get("peers")
        and o.get("sampled_peak_mib")
    ]
    if usage["backend"] != "npu" or not observed or usage["effective_train_tokens"] <= 0:
        return None
    observation = observed[-1]
    labels = observation.get("labels", {})
    chip = labels.get("chip_model", "unknown")
    cap = labels.get("chip_capacity_mib", "")
    world = usage["world"]
    ranks = usage["ranks"]
    if "unknown" in chip.lower() or "," in chip or not cap.isdecimal() or len(ranks) != world:
        return None
    peaks = [r.get("hbm", {}).get("reserved_mib") for r in ranks]
    if any(v is None or v <= 0 for v in peaks):
        return None
    measured = max(observation["sampled_peak_mib"], *peaks)
    hardware = {
        k: v
        for k, v in labels.items()
        if k in ("arch", "chip_model", "chip_capacity_mib", "implementation", "program", "executor", "reception_tiles")
    }
    # Transfer time only from an unbroken fresh training segment at this width.
    if case["start_tokens"] or state.get("checkpoint") or usage["train_seconds"] <= 0:
        return None
    eval_seconds = max((r.get("evaluation_seconds", r.get("eval_seconds", 0)) for r in ranks), default=0)
    return dict(
        model=case["model_id"],
        corpus=case["corpus"],
        update=case["update_tokens"],
        labels=hardware,
        rows=actual, profile=profile,
        length=case["sequence_length"],
        world=world,
        source=descriptor["id"],
        duration=usage["train_seconds"],
        effective=usage["effective_train_tokens"],
        bound_mib=math.ceil(1.25 * measured + 1024),
        capacity_mib=int(cap),
        eval_seconds=eval_seconds,
        eval_tokens=case["evaluation_tokens"],
    )


def calibrate(descriptor, samples):
    """Keep exclusive fallback widths. Shared admission requires multiple like-for-like readings."""
    c = descriptor["metadata"]["r4"]["case"]
    descriptor = deepcopy(descriptor)
    variants = descriptor["variants"]
    extra = []
    sources = set()
    for variant in variants:
        if variant["backend"] != "npu":
            continue
        scope = (
            c["model_id"],
            c["corpus"],
            c["update_tokens"],
            c["sequence_length"],
            variant["chips"],
        )
        groups = {}
        for s in samples:
            profile = json.loads(variant.get("env", {}).get("TIDE_EXECUTION", "null"))
            if s.get("profile") != profile or (not profile and s["rows"] != c["microbatch_rows"]):
                continue
            if tuple(s[k] for k in ("model", "corpus", "update", "length", "world")) == scope:
                groups.setdefault(tuple(sorted(s["labels"].items())), []).append(s)
        for labels, obs in sorted(groups.items()):
            bound = max(o["bound_mib"] for o in obs)
            cap = min(o["capacity_mib"] for o in obs)
            if bound > cap:
                continue
            sources.update(o["source"] for o in obs)
            train_rate = median(o["duration"] / o["effective"] for o in obs)
            eval_rate = median(o["eval_seconds"] / o["eval_tokens"] for o in obs)
            duration = (
                30
                + (c["target_tokens"] - c["start_tokens"]) * train_rate
                + c["evaluation_tokens"] * max(eval_rate, train_rate / 2)
            )
            from .r4_campaign import digest

            calibrated = dict(
                variant,
                id=variant["id"] + "-obs-" + digest(labels)[:8],
                labels=dict(labels),
                seconds=duration,
                min_hbm_mib=bound,
            )
            # Primary, uncalibrated widths remain available for other cards/software revisions.
            extra.append(calibrated)
            if (
                variant["chips"] == 1
                and len({o["source"] for o in obs}) >= 2
                and 2 * bound <= cap
                and duration < 3600
                and c["mode"] == "train"
            ):
                # Conservative prior; actual colocated observations take precedence inside runq.
                shared = dict(
                    calibrated,
                    id=calibrated["id"] + "-share2",
                    hbm_mib=bound,
                    max_workers=2,
                    shared_fraction=0.55,
                )
                shared.pop("min_hbm_mib")
                extra.append(shared)
    if extra:
        # Solver can still use the matching calibrated exclusive estimate for the original width.
        for v in variants:
            durations = [
                w["seconds"] for w in extra if w["chips"] == v["chips"] and w.get("max_workers", 1) == 1
                and w.get("env") == v.get("env")
            ]
            if durations:
                v["seconds"] = max(durations)
        variants.extend(extra)
        ids = [v["id"] for v in variants]
        for v in variants:
            v["restore_from"] = ids
        descriptor["metadata"]["r4"]["resource_sources"] = sorted(sources)
    return descriptor
