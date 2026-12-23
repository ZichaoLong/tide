"""Audit R5 static receiver packing across the frozen inventory without allocating models."""
from collections import Counter
import json
from pathlib import Path

from pilotlab.r5_execution import configure
from tide import ModelConfig, build_topology
from tide.model import reception_groups


def audit(inputs):
    specs = json.loads((inputs / "models.json").read_bytes())
    plan = json.loads((inputs / "research.json").read_bytes())
    assert set(specs) == set(plan["rows"])
    result = []
    for name, spec in sorted(specs.items()):
        if spec["family"] != "tide":
            continue
        config = ModelConfig.from_dict(configure(spec, {"mode": "none"})["config"])
        graph = build_topology(config.topology)
        logical = plan["rows"][name]["window"] * (graph.period if graph.config.timing == "timed" else 1)
        slots = Counter()
        for nodes in graph.regions:
            degrees = tuple(len(graph.incoming[v]) for v in nodes)
            width = max(1, max(degrees))
            full = len(nodes) * width
            slots["original"] += full
            slots["max_original"] = max(full, slots["max_original"])
            slots["by_role"] += sum(len(group) * max(1, max(group)) for role in ("D", "H")
                                    if (group := [d for v,d in zip(nodes,degrees) if graph.nodes[v].role == role]))
            slots["by_degree"] += sum(max(1, d) for d in degrees)
            groups = reception_groups(degrees) if config.reception_layout == "degree" else ()
            slots["split_regions"] += int(bool(groups))
            for group in groups or (range(len(nodes)),):
                size = len(group) * max(1, max(degrees[i] for i in group))
                slots["selected"] += size
                slots["max_selected"] = max(size, slots["max_selected"])
        # One FP32 edge-value tensor. Excludes gradients, allocator and temporary work.
        result.append(dict(model=name, **slots, bytes_per_slot_per_row=logical * config.d * 4))
    return dict(batch=plan["batch"], models=len(specs), tide=len(result),
                changed=[r for r in result if r["split_regions"]],
                largest=sorted(result, key=lambda x:x["max_original"]*x["bytes_per_slot_per_row"], reverse=True)[:10])


if __name__ == "__main__":
    print(json.dumps(audit(Path(__file__).resolve().parents[1] / "docs/evidence/r5"), indent=2))
