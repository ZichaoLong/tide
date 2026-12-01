"""Render budget-matched comparisons of R3 candidates from the signed project endpoints."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
from statistics import mean
from tempfile import NamedTemporaryFile

from render_r3_subjects import PHASES, ROOT, build, checked, compact, require


AXES = ("topology", "memory", "allocation", "aggregation", "sharing")
SUPPORT_KEYS = ("shannon_support_policy", "pool_support_policy")


def signature(value):
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(raw.encode()).hexdigest()


def design_key(config, axis, *, timing_design=False):
    remaining = dict(config)
    if axis == "topology":
        remaining["topology"] = {k:v for k,v in config["topology"].items() if k != "timing"}
    else:
        del remaining[axis]
    if axis == "allocation" or timing_design:
        for key in SUPPORT_KEYS:
            remaining.pop(key, None)
    return signature(remaining)


def point(scores, work, settings, support):
    tokens = sum(w["tokens"] for w in work)
    slots = sum(w["slots"] for w in work)
    candidates = sum(w["candidates"] for w in work)
    full = sum(w["full"] for w in work)
    active = sum(w["tokens"] * w["active"] for w in work) / tokens
    require(tokens > 0 and slots >= candidates >= full > 0 and active > 0, "Invalid activity budget")
    return dict(nll=mean(scores), seeds=scores, full=full/tokens, rate=full/slots, conditional=full/candidates,
                active=active, slots=slots/tokens, sampleTokens=tokens, settings=signature(settings), support=support)


def compact_subject(m):
    config = m["config"]
    stages = {}
    settings = [m["recipe"], m["init"]]
    for phase in PHASES:
        seeds = m["stages"][phase]
        settings.append([[s["batch"], s["lr"]] for s in seeds])
        stages[phase] = point([s["nll"] for s in seeds], [s["work"] for s in seeds], settings,
                              [s.get("support") for s in seeds])
    require(math.isclose(stages["a3"]["active"], m["active"], rel_tol=1e-12), "Activity differs from acceptance")
    if (b := m.get("legacyB")):
        result = checked(ROOT/b["result"], b["resultSHA"])
        last = result["work"][-1]
        work = last["work"]
        activity = work["activity"]
        require(last["tokens"] == result["training"]["tokens"] == b["tokens"] and activity["qualified"]
                and work["input_positions"] == activity["measured_external_tokens"]
                and activity["backbone_total_parameters"] == m["backbone"]
                and result["validation_final"]["nll"] == b["nll"], f'Invalid old B sample {m["id"]}')
        sample = dict(slots=work["candidate_slots"], candidates=work["candidates"], full=work["full"],
                      tokens=work["input_positions"], active=activity["mean_active_backbone_parameters"])
        stages["b"] = point([b["nll"]], [sample], [m["recipe"], m["init"], b["batch"], b["lr"]], [b["support"]])
    return dict(id=m["id"], d=config["d"], topology=m["group"], total=m["total"], backbone=m["backbone"],
                vocab=m["vocab"], stages=stages, controls=m["controls"],
                **{ax:config[ax] for ax in AXES if ax != "topology"},
                other={ax:design_key(config, ax) for ax in AXES},
                timing=design_key(config, "topology", timing_design=True) if m["group"].startswith("multiscale_") else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--control", type=Path, default=ROOT/".local/modelarts-r3/control")
    parser.add_argument("--foundation-src", type=Path, default=ROOT.parent/"graph-execution-foundation/src")
    parser.add_argument("--output", type=Path, default=ROOT/"docs/reports/r3-resource-comparison.html")
    args = parser.parse_args()
    atlas = build(args.control.resolve(), args.foundation_src.resolve())
    subjects = [compact_subject(m) for m in atlas["subjects"]]
    for axis in AXES:
        require(len({(m[axis], m["other"][axis]) for m in subjects}) == len(subjects),
                f"Single-axis counterpart is ambiguous for {axis}")
    controls = {k:dict(nll=m["nll"][2], backbone=m["backbone"], total=m["total"], active=m["active"])
                for k,m in atlas["controls"].items()}
    output = args.output.resolve()
    data = dict(subjects=subjects, controls=controls, audit=atlas["auditSHA"], dataset=atlas["datasetSHA"],
                source=os.path.relpath(ROOT/atlas["audit"], output.parent),
                atlas=os.path.relpath(ROOT/"docs/reports/r3-stage-a-subjects.html", output.parent))
    template = (ROOT/"scripts/templates/r3_resource_comparison.html").read_text()
    contents = template.replace("__COMPARISON_DATA__", compact(data).replace("<", r"\u003c"))
    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", dir=output.parent, delete=False, encoding="utf-8") as file:
        file.write(contents)
        tmp = Path(file.name)
    tmp.chmod(0o644)
    tmp.replace(output)
    print(f'{len(subjects)} subjects, {len(controls)} accepted controls · {output}')


if __name__ == "__main__":
    main()
