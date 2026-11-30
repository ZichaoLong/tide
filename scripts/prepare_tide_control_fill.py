"""Freeze a finite Stage A backfill from the currently qualified R3 activities."""
import argparse
from collections import Counter
from pathlib import Path
import sys
import time

from tide_portable import read, require, sha


def prepare(area, destinations, limit, through="a1"):
    from pilotlab.catalog3 import match_control_catalog
    from pilotlab.cloud_campaign3 import CloudCampaign
    from pilotlab.scheduler3 import freeze_json

    root = area / "campaign/campaign"
    path = root / ("early-control-full.json" if through == "a3" else "early-control-fill.json")
    if path.exists():
        return read(path)
    state = read(area / "state.json")
    campaign = CloudCampaign(root, [], state["accepted"])
    subjects = [m for m in campaign.subjects if m["id"] in campaign.selected]
    activities = {m["id"]: campaign.selected[m["id"]]["activity"] for m in subjects}
    catalog = match_control_catalog(subjects, activities, window=campaign.protocol["sequence_length"])
    require(catalog["qualified"], str(catalog["reasons"][:3]))
    status = read(area / "status.json")
    require(abs(time.time() - status["observed_unix"]) < 180, "stale allocation observation")
    allocations = {}
    for name in destinations:
        node = status["nodes"][name]
        require(node["ready"] and not node["terminal"], "allocation unavailable: " + name)
        allocations[name] = node["id"]
    counts = Counter(m["control_id"] for m in catalog["matches"])
    ordered = sorted(catalog["controls"], key=lambda m: (-counts[m["id"]], m["id"]))
    limit = len(ordered) if limit is None else limit
    require(0 < limit <= len(ordered) and allocations, "invalid backfill width or destinations")
    record = dict(schema="tide-r3-early-controls/v1", at=time.time(),
                  production_sha256=state["production_sha256"], allocations=allocations,
                  subjects=[m["id"] for m in subjects], models=catalog["controls"],
                  input_sha256=catalog["input_sha256"], catalog_sha256=catalog["resolved_catalog_sha256"],
                  matches=[{k:m[k] for k in ("subject_id","kind","control_id")} for m in catalog["matches"]],
                  admitted=[m["id"] for m in ordered[:limit]], through=through)
    freeze_json(path, record)
    return record


def bind_catalog_runtime(area):
    spec = read(area / "payload/production.json")
    require(sha(area / "initial-tasks.json") == spec["initial_tasks_sha256"], "different initial inventory")
    for r in read(area / "initial-tasks.json"):
        task = read(r["path"])
        if task["model"].get("config", {}).get("shannon_support_policy") == "weak-log-v1":
            base = area / "payload/bases" / r["source"] / "foundation/src"
            config = base / "tide/config.py"
            require(sha(config) == spec["files"][str(config.relative_to(area / "payload"))], "different foundation")
            sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(base)]
            return
    raise ValueError("frozen catalog runtime is missing")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--control", type=Path, required=True)
    parser.add_argument("--allocation", action="append", required=True)
    parser.add_argument("--models", type=int)
    parser.add_argument("--through", choices=("a1", "a3"), default="a1")
    args = parser.parse_args()
    area = args.control.resolve()
    bind_catalog_runtime(area)
    report = prepare(area, args.allocation, args.models, args.through)
    print(f'{len(report["subjects"])} subjects, {len(report["models"])} candidate controls, {len(report["admitted"])} backfilled')
