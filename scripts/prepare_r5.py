"""Freeze R5 research and runq admission identities."""

import csv
import json
import argparse
from pathlib import Path
from pilotlab.r4_campaign import write, initial_tasks
from pilotlab.r4_train_data import Corpus
from pilotlab.r5_campaign import prepare


def build(root, spec):
    if spec.exists() or (root / "research.json").exists():
        raise FileExistsError("choose a new research directory")
    data = {
        k: json.loads((root / "data" / k / "manifest.json").read_bytes()) for k in ("wikitext", "fineweb")
    }
    if data["fineweb"]["splits"]["train"]["effective_tokens"] < 512 * 2**20:
        raise ValueError("insufficient R5 input")
    plan, models = prepare({k: v["dataset_id"] for k, v in data.items()}, Corpus(root / "data/fineweb"))
    tasks = initial_tasks(plan)
    write(root / "models.json", models)
    write(root / "research.json", plan)
    with (root / "candidates.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=[
                "id",
                "cohort",
                "seeds",
                "family",
                "width",
                "layers",
                "backbone",
                "full_parameters",
                "topology",
                "n",
                "timing",
                "residual",
                "scoring",
                "window",
                "control",
                "content",
                "reception",
                "memory",
                "edges",
                "max_region",
                "hub_in",
            ],
            extrasaction="ignore",
            lineterminator="\n",
        )
        writer.writeheader()
        for key, row in plan["rows"].items():
            graph = row["graph"] or {}
            writer.writerow(
                dict(
                    id=key,
                    **row,
                    **row["parameters"],
                    edges=graph.get("edges"),
                    max_region=graph.get("region_size", {}).get("max"),
                    hub_in=graph.get("degrees", {}).get("H", {}).get("incoming", {}).get("max"),
                )
            )
    write(
        spec,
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
    print(plan["batch"], len(plan["rows"]), len(tasks))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--inputs", type=Path, required=True)
    p.add_argument("--spec", type=Path, required=True)
    a = p.parse_args()
    build(a.inputs, a.spec)
