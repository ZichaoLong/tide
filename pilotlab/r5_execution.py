"""Portable R5 execution choices. The training recipe is fixed separately."""

from __future__ import annotations

import json
import math
import statistics

from .r4_campaign import digest

VERSION = "capacity-011"
MODES = ("none", "reception", "regions")


def options(row, case):
    """High-throughput first, ending at one row. All widths retreat together."""
    tide = row["family"] == "tide"
    timed = row["timing"] == "timed"
    window = case["sequence_length"]
    big = row["n"] >= 32 or (row["graph"] or {}).get("nodes", 0) > 180
    d = row["width"]
    if not tide:
        rows = 24
    elif timed:
        if row["n"] >= 64:
            rows = 2
        elif big:
            rows = 2 if d >= 256 else 4
        else:
            rows = 16 if row["n"] <= 8 and d == 128 else 8
    elif row["cohort"] == "E" and row["n"] >= 32:
        rows = (4 if d >= 256 else 8) if row["n"] >= 64 else (8 if d >= 256 else 16)
    elif window > 128:
        rows = 8 if window == 256 else 4
    elif row["cohort"] == "G":
        rows = 16
    else:
        rows = 16 if d >= 256 or big else 24
    rows = min(rows, max(1, math.ceil(case["update_tokens"] * 1.5 / window)))
    mode = "reception" if tide and timed else "none"
    if case["mode"] == "eval":
        # No activations are retained under no_grad. Row backoff happens inside evaluation.
        return [(1, "none", 32), (1, "none", 8), (1, "none", 4)] if tide else [(1, "none", 32)]
    # A mode switch may be worthwhile before halving an efficient physical batch.
    choices = [(rows, mode, 32)]
    if tide:
        if mode == "none":
            choices.append((rows, "reception", 16))
        elif rows > 1:
            choices.append((rows, "reception", 8))
        if rows > 2:
            choices.append((rows // 2, "reception", 8))
        if rows > 5:
            choices.append((2, "reception", 8))
        choices.extend([(1, "reception", 8), (1, "regions", 4)])
    else:
        choices.extend((m, "none", 32) for m in (8, 4, 2, 1) if m < rows)
    return list(dict.fromkeys(choices))


def encode(profile):
    return json.dumps(profile, separators=(",", ":"), sort_keys=True)


def decode(value):
    p = json.loads(value)
    if (
        not isinstance(p, dict)
        or set(p) != {"rows", "eval", "tile", "mode", "tier", "compare"}
        or any(type(p[k]) is not int or p[k] < 1 for k in ("rows", "eval", "tile"))
        or p["tile"] not in (4, 8, 16, 32)
        or p["mode"] not in MODES
        or type(p["tier"]) is not int
        or p["tier"] < 0
        or type(p["compare"]) is not bool
    ):
        raise ValueError("invalid physical execution profile")
    return p


def apply_profiles(desc, row):
    case = desc["metadata"]["r4"]["case"]
    choices = options(row, case)
    variants = []
    seen = set()
    for tier, (rows, mode, tile) in enumerate(choices):
        for v in desc["variants"]:
            world = v["chips"]
            cap = math.ceil(1.5 * case["update_tokens"] / case["sequence_length"] / world)
            m = min(rows, cap)
            # A width cap can turn several nominal row reductions into the same allocation.
            # Keep each physical training shape once. Width one covers every tier.
            identity = (world, m, mode, tile)
            if identity in seen:
                continue
            seen.add(identity)
            p = dict(
                rows=m,
                mode=mode,
                tile=tile,
                tier=tier,
                eval=(1 if tier else 8) if case["mode"] == "eval" else min(8, rows),
                compare=(
                    tier == 0
                    and m >= 2
                    and case["mode"] == "train"
                    and case["target_tokens"] - case["start_tokens"] >= 2**20
                ),
            )
            identifier = f"n{world}-m{m}-{mode[0] if mode != 'regions' else 'g'}{tile}-t{tier}"
            seconds = estimate(row, case, p, v["seconds"], world)
            variants.append(
                dict(v, id=identifier, env={"TIDE_EXECUTION": encode(p)}, seconds=seconds, memory_level=tier)
            )
    ids = [v["id"] for v in variants]
    for v in variants:
        v["restore_from"] = ids
    desc["variants"] = variants
    desc["capacity"] = dict(
        key=digest(
            [
                VERSION,
                case["model_id"],
                row.get("model_sha256"),
                case["sequence_length"],
                case["update_tokens"],
                case["precision"],
                case["mode"],
                choices,
            ]
        ),
        attempts=len(choices) + 2,
        concurrent=2,
    )
    desc["scope"].update(policy=VERSION, precision=case["precision"])
    return desc


def speedup(row, case, world):
    """Conservative shape-class interpolation of short FP32 2048-target updates."""
    if world == 1:
        return 1
    wide = row["cohort"] == "E" and row["n"] >= 32
    if wide and row["n"] >= 64 and row["width"] >= 256:
        curve = (1.90, 3.45, 6.0 if row["timing"] == "timed" else 5.3)
    elif wide:
        curve = (1.75, 3.0, 4.6)
    elif row["cohort"] == "G":
        curve = (1.8, 1.9, 1.9)
    elif row["family"] == "moe":
        curve = (1.0, 1.0, 1.0)
    elif row["family"] == "transformer":
        curve = (1.2, 1.2, 1.2)
    elif row["cohort"] == "D" and row["width"] >= 256:
        curve = (1.8, 2.15, 2.2)
    else:
        curve = (1.45, 1.7, 1.8)
    # Do not project the same saturation point onto the larger update track.
    gain = dict(zip((2, 4, 8), curve))[world]
    if case["update_tokens"] > 2048:
        gain = max(gain, world**0.6)
    return min(gain, max(1, case["update_tokens"] / case["sequence_length"] / 2))


def estimate(row, case, profile, baseline, world):
    # Scheduling priors only. Complete target measurements supersede these.
    rate = reference_rate(row)
    if rate is None:
        return baseline
    seconds = (case["target_tokens"] - case["start_tokens"] + case["evaluation_tokens"]) / rate
    return max(30, seconds / speedup(row, case, world) * (1 + 0.25 * profile["tier"]))


def reference_rate(row):
    if row["family"] == "transformer":
        return 25000 if row["width"] == 128 else 9500
    if row["family"] == "moe":
        return 4700 if row["width"] == 128 else 3000
    if row["cohort"] == "E":
        i = sum(row["n"] >= bound for bound in (16, 32, 64))
        if row["timing"] == "timed":
            return ([270, 155, 90, 45] if row["width"] == 128 else [155, 95, 55, 27])[i]
        return ([620, 480, 320, 160] if row["width"] == 128 else [400, 290, 175, 70])[i]
    if row["cohort"] == "G":
        return 150 if row["graph"]["nodes"] > 100 else 320
    if row["cohort"] not in ("C", "D", "F", "H", "J"):
        return None
    return 560 if row["width"] == 128 else 370


def configure(spec, profile):
    if spec["family"] != "tide":
        if profile["mode"] != "none":
            raise ValueError("recomputation requested outside Tide")
        return spec
    config = spec["config"]
    # Preserve the frozen scientific specification. Only change the physical
    # layout on the validated family. The foundation also checks actual padding.
    layout = {}
    if (config.get("aggregation", "source_residual") == "source_residual"
            and config.get("region_batch_size", 1) == 1
            and config.get("shannon_support_policy", "strict") == "strict"
            and config.get("topology", {}).get("partition") == "mixed"):
        layout["reception_layout"] = "degree"
    return dict(
        spec,
        config=dict(
            config, **layout,
            checkpoint_reception=profile["mode"] == "reception",
            checkpoint_regions=profile["mode"] == "regions",
        ),
    )


class RowTrial:
    """Compare two sizes on productive updates. Save one decision per placement signature."""

    def __init__(self, p, world, labels, progress):
        self.p = p
        self.key = digest([world, labels, p])[:16]
        self.history = progress.setdefault("row_trials", {})
        self.entry = self.history.setdefault(
            self.key,
            dict(
                samples=[],
                selected=None,
                world=world,
                profile=p,
                chip=labels.get("chip_model"),
                capacity_mib=labels.get("chip_capacity_mib"),
            ),
        )
        self.rows = p["rows"]
        if not p["compare"]:
            self.entry["selected"] = self.rows

    def next(self):
        if self.entry["selected"]:
            return self.entry["selected"]
        # The first update at each size can be relatively expensive.
        n = len(self.entry["samples"])
        return self.rows if n < 3 else max(1, self.rows // 2)

    def record(self, seconds, tokens):
        if self.entry["selected"]:
            return False
        if not math.isfinite(seconds) or seconds <= 0 or tokens <= 0:
            raise ValueError("invalid microbatch measurement")
        samples = self.entry["samples"]
        samples.append(round(tokens / seconds, 6))
        if len(samples) == 6:
            large, small = statistics.mean(samples[1:3]), statistics.mean(samples[4:6])
            self.entry["selected"] = self.rows if large > 1.05 * small else max(1, self.rows // 2)
            return True
        return False
