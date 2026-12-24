"""Generate R5 J from the frozen registry and a checked, complete return. No site access."""

import argparse
from collections import Counter
import itertools
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pilotlab.r4_campaign import digest, write
from pilotlab.r5_models import baseline, describe
from scripts.r5_policy import build
from scripts.r5_return import read
from scripts.remote_site.policy import package_policy

FROZEN = ROOT / "docs/evidence/r5"
SEEDS = [5051, 5052]
RECIPE = {
    "J-dense": "A-d128-l6-f2-e0-k0",
    "J-moe": "A-d128-l6-f2-e8-k2",
    "J-xor64": "G-moe-s3-fixed",
    "J-lattice-128-regional-source": "F-lattice-regional",
    "J-lattice-128-private-light": "F-lattice-receive",
    "J-multi-128-private-light": "F-multi-receive",
}
LONG = {"J-dense", "J-moe", "J-lattice-128-regional-source", "J-lattice-128-private-light"}
# Same FineWeb stream as batch96. Independently audited at the earlier endpoint.
SAMPLE24 = {
    "sequential": dict(documents=31333, dominant_tokens=17699705, rows=218185, single=3344,
                       tokens=25165824, updates=12288,
                       order_sha256="f2aa779dca68344cea16713a3cea79895144a7824250d01b7362a30596a2bcec"),
    "mix1": dict(documents=206361, dominant_tokens=1784366, rows=218185, single=15,
                 tokens=25165824, updates=12288,
                 order_sha256="336e6e2e1c0736903aa065c327ee8d928f8c2c71576f682492e4dd0c619a40b3"),
}


def panel(models):
    entries = {}
    views = {k: set() for k in ("recipe", "receive", "route")}

    def add(view, name, spec, arm="mix1", rate=0.0003, long=False):
        row = entries.setdefault(name, dict(model_id=name, spec=spec, recipes=[]))
        if row["spec"] != spec:
            raise ValueError("two definitions of " + name)
        views[view].add((name, arm, rate))
        recipe = dict(sampling_arm=arm, lr=rate, long96=long, priority=33 if long else 30)
        if recipe not in row["recipes"]:
            row["recipes"].append(recipe)

    for name, old in RECIPE.items():
        for arm, rate in itertools.product(("sequential", "mix1"), (0.0003, 0.0006)):
            add("recipe", name, models[old], arm, rate, name in LONG and arm == "mix1")
    for topology, width, score, reception in itertools.product(
        ("lattice", "exchange", "multi"), (128, 256), ("regional", "private"), ("source", "light")
    ):
        template = models[f"F-{topology}-regional"]
        cfg = dict(template["config"], d=width, ffn_width=2*width, kv_width=width//2)
        if score == "private":
            cfg["scoring"] = score
        if reception == "light":
            cfg["aggregation"] = "incoming_light_64"
        name = f"J-{topology}-{width}-{score}-{reception}"
        add("receive", name, dict(template, config=cfg), long=name in LONG)
    for count, mode in itertools.product((16, 64), ("home", "repartition", "hierarchy", "global")):
        spec = baseline(128, 4, experts=count, k=1, local=None if mode == "global" else mode)
        add("route", f"J-e{count}-{mode}", spec, long=count == 64)
    if len({digest(m["spec"]) for m in entries.values()}) != len(entries):
        raise ValueError("duplicate model specification")
    return dict(group="J", models=list(entries.values()), seeds=SEEDS, probe_priority=35), views


def generate(plan, models, snap):
    if (digest(models) != plan["model_table_sha256"] or snap["policies"]
            or (plan["data_seed"], plan["sequence_length"], plan["default_update_tokens"]) != (62001,128,2048)):
        raise ValueError("J requires the original R5 table and no prior manual policies")
    spec, views = panel(models)
    step = build(plan, snap, "append", {}, embedded=spec)["steps"][0]
    ids = {view: [] for view in (*views, "follow")}
    for desc in step["add"]:
        meta = desc["metadata"]["r4"]
        c = meta["case"]
        if meta["stage"] == "exploration24":
            for view, members in views.items():
                if (c["model_id"], c["sampling_arm"], c["lr"]) in members:
                    ids[view].append(desc["id"])
            expected = SAMPLE24[c["sampling_arm"]]
            desc["metadata"]["result_equals"].update({"work.document_batches."+k: v for k,v in expected.items()})
        elif meta["stage"] == "long96":
            ids["follow"].append(desc["id"])
            desc["priority"] = 32
    step["worksets"] = {name:[dict(case=sorted(keys))] for name,keys in ids.items()}
    keys = {d["id"] for d in step["add"]}
    if (keys.intersection(snap["members"]) or len(keys) != len(step["add"]) or len(keys) != 200
            or {k:len(v) for k,v in ids.items()} != dict(recipe=48, receive=48, route=16, follow=24)):
        raise ValueError("unexpected task collision or appendix size")
    return package_policy(step, batch=snap["batch"], baseline=snap["baseline"], site=snap["site"])


def registry(policy):
    """Portable offline checks without a dependency on torch or the field data files."""
    step, = policy["steps"]
    models, cases = {}, {}
    for desc in step["add"]:
        case = desc["metadata"]["r4"]["case"]
        name = case["model_id"]
        cases[desc["id"]] = digest(case)
        if name in models:
            continue
        row = describe(case["model"])
        if row["graph"]:
            row["graph"] = {k: row["graph"][k] for k in ("edges_sha256", "degree_sha256")}
        models[name] = row
    return dict(batch=policy["batch"], baseline=policy["baseline"], site=policy["site"],
                policy_sha256=policy["sha256"], step=digest(step), models=models, cases=cases)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--registry", type=Path, help="also save the compact offline verification table")
    args = parser.parse_args()
    plan, models = [json.loads((FROZEN / name).read_bytes()) for name in ("research.json", "models.json")]
    policy = generate(plan, models, read(args.snapshot))
    if args.output.exists() and json.loads(args.output.read_bytes()) != policy:
        raise ValueError("choose a fresh policy path")
    write(args.output, policy)
    if args.registry:
        rows = registry(policy)
        if args.registry.exists() and json.loads(args.registry.read_bytes()) != rows:
            raise ValueError("the registered appendix differs")
        args.registry.write_text(json.dumps(rows, sort_keys=True, indent=2, ensure_ascii=False)+"\n")
    tasks = policy["steps"][0]["add"]
    counts = Counter(d["metadata"]["r4"]["stage"] for d in tasks)
    print(policy["sha256"], len(tasks), dict(counts))
    print("two checkpoint groups, model + Adam moments (GiB)",
          round(sum(24*d["metadata"]["r4"]["full_parameters"] for d in tasks)/2**30, 2))


if __name__ == "__main__":
    main()
