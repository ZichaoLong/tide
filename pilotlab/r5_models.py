"""Finite R5 study registry and parameter attribution. No device discovery."""

from itertools import product
from collections import Counter
import math
from .r4_campaign import digest

GROUPS = {
    "A": "Dense、Top-1/2 MoE 预算对照",
    "B": "专家访问范围、局部残差与私有历史",
    "C": "同图规模下邻接、恒等通道与控制交叉",
    "D": "全图、分段、带权、局部及窄残差",
    "E": "Hub 分组、有限交换和异时读出",
    "F": "控制简化及容量再分配",
    "G": "区域扩展与固定或增长的活动预算",
    "H": "FC、交换轮数、负例、长窗口和补配",
}


def tide(d, top, **kw):
    opts = dict(
        d=d,
        topology=top,
        memory="S",
        allocation="quad",
        aggregation="source_residual",
        budget=2,
        ffn_width=d * 2,
        sharing="region_shared",
    )
    opts.update(kw)
    spec = dict(family="tide", config=opts)
    if top.get("timing") == "timed":
        spec["readout_policy"] = "timed_last_nonempty_tick_in_period_v1"
    return spec


def baseline(d, layers, ratio=2, experts=0, k=2, local=None):
    spec = dict(
        family="moe" if experts else "transformer",
        d=d,
        layers=layers,
        heads=d // 32,
        ffn_width=d * ratio,
        window=128,
    )
    if experts:
        spec.update(
            experts=experts, top_k=k, router_gate="full-softmax-selected" if k == 1 else "selected-softmax"
        )
    if local:
        spec.update(local=local, group_size=4)
    return spec


def designs():
    from .local_moe import MODES

    ds = (128, 256)
    for d, l, ratio, (e, k) in product(ds, (3, 6), (1, 2, 4), ((0, 0), (8, 1), (8, 2), (16, 2))):
        if l == 3 and e == 16:
            continue
        yield "A", f"d{d}-l{l}-f{ratio}-e{e}-k{k}", baseline(d, l, ratio, e, k), 1
    # Match the two 7.4–7.6 M anchors, keeping the six-layer expert grid.
    # These are high-activity controls. No claim about sparse efficiency.
    for d, l, f, e, k in [
        (256, 7, 1024, 0, 0),
        (256, 6, 896, 0, 0),
        (256, 6, 432, 3, 2),
        (128, 11, 400, 4, 3),
        (256, 12, 160, 3, 2),
        (256, 6, 256, 5, 4),
    ]:
        spec = baseline(d, l, 2, e, k)
        spec["ffn_width"] = f
        yield "A", f"match-d{d}-l{l}-w{f}-e{e}-k{k}", spec, 1
    for d, l, mode in product(ds, (3, 6), MODES):
        yield "B", f"d{d}-l{l}-{mode}", baseline(d, l, 2, 16, 2, mode), 2
    for d, kind, res, score in product(
        ds, ("adjacent", "xor", "rewired"), ("none", "local"), ("regional", "private")
    ):
        top = dict(kind="lattice", depth=2, n=16)
        top.update(dict(rewire_seed=72179) if kind == "rewired" else dict(neighbor=kind))
        yield "C", f"d{d}-{kind}-{res}-{score}", tide(d, top, scoring=score, residual=res), 2
    for d, kind, res in product(
        ds, ("exchange", "multiscale"), ("none", "whole", "stages", "weighted", "local", "narrow")
    ):
        top = (
            dict(kind=kind, depth=1, rounds=2, n=16)
            if kind == "exchange"
            else dict(kind=kind, profile="compact-5-dd4", n=16, hubs=2, partition="group")
        )
        yield "D", f"d{d}-{kind}-{res}", tide(d, top, residual=res, scoring="private", memory="X"), 2
    for d, n, mode, timing in product(
        ds, (8, 16, 32, 64), ("none", "two", "bank", "binary"), ("settle", "timed")
    ):
        h = dict(none=0, two=2, bank=n // 8, binary=n // 4)[mode]
        top = dict(
            kind="multiscale",
            n=n,
            profile="compact-5-dd4",
            timing=timing,
            period=6,
            hubs=h,
            hub_tree=mode == "binary",
            partition="mixed" if mode == "two" else "group",
        )
        if h:
            top["probes"] = [1, 1, 1]
        clock = dict(
            position_period=6,
            position_origin="absolute",
            kv_window=768,
            short_decay=math.log(2) / 48,
            ssd_stride=6,
        )
        yield (
            "E",
            f"d{d}-n{n}-{mode}-{timing}",
            tide(d, top, memory="X", clock=clock, checkpoint_reception=(n >= 32 or timing == "timed")),
            1,
        )
    for name, top in (
        ("lattice", dict(kind="lattice", n=8, depth=2)),
        ("exchange", dict(kind="exchange", n=8, depth=1, rounds=2)),
        ("multi", dict(kind="multiscale", n=8, profile="compact-5-dd4", hubs=2)),
    ):
        for label, kw in (
            ("regional", {}),
            ("encoded", dict(scoring="encoded")),
            ("private", dict(scoring="private")),
            ("ffn", dict(scoring="private", ffn_width=384)),
            ("kv", dict(scoring="private", kv_width=128)),
            ("receive", dict(scoring="private", aggregation="incoming_light_64")),
            ("uniform", dict(scoring="uniform")),
            ("adapters", dict(scoring="private", adapter_rank=16)),
        ):
            yield (
                "F",
                name + "-" + label,
                tide(128, top, memory="K", residual="local", kv_width=64, **kw)
                if label != "kv"
                else tide(128, top, memory="K", residual="local", **kw),
                2,
            )
    for arch, level, policy in product(("tree", "multi", "moe"), range(4), ("fixed", "growing")):
        k = 1 if policy == "fixed" else (2, 2, 4, 4)[level]
        if arch == "tree":
            spec = tide(
                128,
                dict(kind="lattice", depth=level + 1, n=4, neighbor="xor"),
                scoring="private",
                residual="local",
                budget=k,
            )
        elif arch == "multi":
            spec = tide(
                128,
                dict(
                    kind="multiscale",
                    profile=("compact-5-dd4", "compact-7", "compact-9", "compact-15")[level],
                    n=8,
                    hubs=2,
                    hub_tree=True,
                ),
                scoring="private",
                residual="local",
                budget=k,
                memory="X",
            )
        else:
            spec = baseline(128, 4, 2, 8 * 2**level, k, "exchange")
        yield "G", f"{arch}-s{level}-{policy}", spec, 2
    for d, n in product(ds, (8, 16)):
        for kind, top in (
            ("fc", dict(kind="fc", layers=4, n=n)),
            ("repeat", dict(kind="lattice", depth=2, n=n, neighbor="repeat")),
            ("stride", dict(kind="lattice", depth=2, n=n, neighbor="stride")),
            ("short", dict(kind="exchange", depth=1, rounds=1, n=n, hubs=1)),
            ("cover", dict(kind="exchange", depth=1, rounds=n.bit_length() - 1, n=n)),
        ):
            yield "H", f"d{d}-n{n}-{kind}", tide(d, top, budget=1, memory="K"), 1
    for d, window, base in product(ds, (256, 512), ("dense", "moe", "kv")):
        if base == "kv":
            spec = tide(
                d,
                dict(kind="lattice", depth=1, n=4),
                memory="K",
                scoring="private",
                residual="local",
                clock={"kv_window": window * 5},
            )
        else:
            spec = baseline(d, 4, 2, 8 if base == "moe" else 0)
        spec["window"] = window
        yield "H", f"d{d}-w{window}-{base}", spec, 1


def category(name):
    if name.startswith("embedding."):
        return "vocabulary"
    if any(w in name for w in (".ffn.", ".experts.", ".gate_up.", ".down.")):
        return "content"
    if name.startswith("core.receive."):
        return "reception"
    if any(w in name for w in ("core.describe.", "core.regional.", ".router", ".pair.")):
        return "control"
    if any(w in name for w in ("core.memories.", ".attention.", ".history.")):
        return "memory"
    return "representation" if name.startswith("core.inputs.") else "other"


def describe(spec, vocab=8192):
    import torch
    from tide.structure import summarize_graph
    from .models3 import build_model, parameter_counts

    with torch.device("meta"):
        model = build_model(spec, vocab)
    count = parameter_counts(model)
    classes, adapters = Counter(), Counter()
    for name, p in model.named_parameters():
        classes[category(name)] += p.numel()
        if name.endswith((".left", ".right")):
            adapters[category(name)] += p.numel()
    if sum(classes.values()) != count["whole_model_parameters"]:
        raise ValueError("unclassified parameter")
    cfg = spec.get("config", {})
    top = cfg.get("topology", {})
    structure = summarize_graph(model.core.graph) if spec["family"] == "tide" else None
    return dict(
        model_sha256=digest(spec),
        family=spec["family"],
        width=model.d,
        layers=len(structure["widths"]) if structure else spec["layers"],
        window=spec.get("window", 128),
        backbone=count["backbone_total_parameters"],
        full_parameters=count["whole_model_parameters"],
        parameters=classes,
        adapters=adapters,
        graph=structure,
        topology=top.get("kind", spec.get("local", spec["family"])),
        n=top.get("n", spec.get("experts", 0)),
        timing=top.get("timing", "settle"),
        residual=cfg.get("residual", "none"),
        scoring=cfg.get("scoring", "regional") if cfg else "n/a",
    )


def registry():
    rows, models, groups = {}, {}, {k: [] for k in GROUPS}
    seen = {}
    for group, name, spec, seeds in designs():
        key = f"{group}-{name}"
        if key in rows or digest(spec) in seen:
            raise ValueError((key, seen.get(digest(spec))))
        row = describe(spec)
        seen[digest(spec)] = key
        rows[key] = dict(row, cohort=group, seeds=seeds)
        models[key] = spec
        groups[group].append(key)
    assert sum(r["seeds"] for r in rows.values()) == 384
    return rows, models, groups
