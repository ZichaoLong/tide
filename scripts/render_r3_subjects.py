"""Render the R3 subject atlas from accepted Stage A, calibration and formal training results."""
import argparse
import copy
import hashlib
import json
import math
import os
import sys
from pathlib import Path
from statistics import mean
from tempfile import NamedTemporaryFile

ROOT = Path(__file__).resolve().parents[1]
PHASES = {"a1": ("selection_a1", 262144), "a2": ("selection_a2", 1048576), "a3": ("confirmation", 2097152)}
SEEDS = (2026112001, 2026112002)
MATCHES = ("dense_total", "dense_active", "moe_joint")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def compact(data):
    return json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def checked(path, expected):
    data = Path(path).read_bytes()
    require(digest(data) == expected, f"Archived SHA-256 differs for {path}")
    return json.loads(data)


def bound(ref):
    return checked(ref["path"], ref["sha256"])


def evidence_path(path):
    return os.path.relpath(path, ROOT)


def structural_model(spec):
    if spec["family"] != "tide":
        return spec
    config = {k:v for k,v in spec["config"].items() if k not in ("shannon_support_policy", "pool_support_policy")}
    return {**spec, "config":config}


def work_sample(task, result, choice):
    samples = result["work"]
    origin = None
    if not samples:
        if task["phase"] == "a3":
            inherited, = (r for r in choice["activity"].get("inherited_samples", [])
                          if r["seed"] == task["seed"] and r["task_id"] == task["id"])
            result_ref, cp = inherited["result"], inherited["checkpoint"]
        else:
            adapter = result["execution_adapter"]
            result_ref, cp = adapter["original_result"], adapter["checkpoint"]
        training = result["training"]
        old = bound(result_ref)
        require(training["segment_steps"] == 0 and old["id"] == task["id"]
                and result["checkpoint"]["state_sha256"] == cp["state_sha256"] == old["checkpoint"]["state_sha256"]
                and old["training"]["tokens"] == cp["tokens"] == training["tokens"]
                and old["training"]["steps"] == cp["steps"] == training["steps"],
                "Activity comes from another endpoint")
        samples = old["work"]
        origin = evidence_path(result_ref["path"])
    sample = samples[-1]
    require(sample["tokens"] == result["training"]["tokens"], "Activity sample did not reach phase endpoint")
    return sample["work"], origin


def phase_rows(model_id, phase, choice, refs, spec, graph_hashes):
    name, exposure = PHASES[phase]
    rows = []
    for ref in choice[name]:
        task_path, result_path = ref["task_path"], ref["result_path"]
        proof = refs[task_path, result_path]
        task = checked(task_path, proof["task_sha256"])
        result = checked(result_path, proof["result_sha256"])
        valid = result["validation_final"]
        require(task["id"] == result["id"] and result["task_sha256"] == proof["task_sha256"]
                and task["source_identity"] == result["source_identity"]
                and task["model_id"] == model_id and task["recipe_id"] == choice["recipe_id"]
                and task["phase"] == phase and result["status"] == "completed"
                and result["training"]["tokens"] == task["target_tokens"] == exposure
                and valid["status"] == "completed" and valid["split"] == "selection"
                and valid["state_policy"].startswith("fixed article windows from cold state")
                and valid["tokens"] == 16384 and math.isfinite(valid["nll"]), f"Invalid endpoint {task_path}")
        cfg = task["model"].get("config", {})
        if spec["family"] == "tide":
            for fname, sha in graph_hashes.items():
                values = {v for k, v in task["source_identity"]["source_files"].items() if k.endswith("/tide/"+fname)}
                require(values == {sha}, f"Topology implementation differs in {task_path}")
        require(structural_model(task["model"]) == structural_model(spec), f"Model differs from catalog in {task_path}")
        row = dict(seed=task["seed"], batch=task["batch_size"], lr=task["lr"], steps=result["training"]["steps"],
                   device=result["device"].split(":")[0], tokens=exposure, evalTokens=valid["tokens"], nll=valid["nll"],
                   data=task["source_identity"]["data_manifest_sha256"], precision=task["precision"], length=task["sequence_length"],
                   task=evidence_path(task_path), result=evidence_path(result_path),
                   taskSHA=proof["task_sha256"], resultSHA=proof["result_sha256"])
        if cfg and cfg["allocation"] in ("shannon", "pool"):
            row["support"] = cfg.get(cfg["allocation"] + "_support_policy", "strict")
        if spec["family"] == "tide":
            work, inherited = work_sample(task, result, choice)
            active = work["activity"]
            require(active["qualified"] and active["measured_external_tokens"] == work["input_positions"]
                    and 0 <= work["full"] <= work["candidates"] <= work["candidate_slots"]
                    and work["candidate_slots"] > 0
                    and active["backbone_total_parameters"] == choice["activity"]["backbone_total_parameters"],
                    f"Invalid work counters in {result_path}")
            row["work"] = dict(slots=work["candidate_slots"], candidates=work["candidates"], full=work["full"],
                               positive=work["positive_messages"], tokens=active["measured_external_tokens"],
                               active=active["mean_active_backbone_parameters"], origin=inherited)
        rows.append(row)
    rows.sort(key=lambda r:r["seed"])
    require(tuple(r["seed"] for r in rows) == SEEDS, f"Different seeds for {model_id}/{phase}")
    return rows


def encode_graph(graph):
    inputs, outputs = set(graph.input_nodes), set(graph.output_nodes)
    require([n.id for n in graph.nodes] == list(range(len(graph.nodes))), "Graph node IDs differ from table indices")
    nodes = [[n.layer, n.position, n.local, n.role, n.region, n.id in inputs, n.id in outputs,
              len(graph.incoming[n.id]), len(graph.outgoing[n.id])] for n in graph.nodes]
    edges = [[e.src, e.dst, e.source_class, e.delay] for e in graph.edges]
    require(sum(n[-2] for n in nodes) == sum(n[-1] for n in nodes) == len(edges), "Graph degree sum differs")
    return dict(widths=graph.widths, period=graph.period, regions=len(graph.regions), nodes=nodes, edges=edges)


def add_formal_results(area, items, specs, dataset):
    ledger = json.loads((area/"state.json").read_bytes())
    status = json.loads((area/"status.json").read_bytes())
    completed = 0
    for fp, entry in ledger["accepted"].items():
        task_path = entry["task_path"]
        raw = Path(task_path).read_bytes()
        task = json.loads(raw)
        if task["phase"] != "b":
            continue
        mid = task["model_id"]
        item = items[mid]
        receipt = json.loads(Path(entry["receipt_path"]).read_bytes())
        proof = receipt["artifacts"]
        verdict = checked(entry["verdict_path"], proof["project-verdict.json"]["sha256"])
        result_sha = proof["result.json"]["sha256"]
        result = checked(entry["result_path"], result_sha)
        valid = result["validation_final"]
        require(fp == digest(raw) == result["task_sha256"] == receipt["fingerprint"] == verdict["fingerprint"]
                and task["id"] == result["id"] == receipt["task"] == verdict["task"]
                and receipt["status"] == verdict["status"] == result["status"] == "completed"
                and not verdict["eligibility_reasons"] and "legacyB" not in item
                and task["recipe_id"] == item["recipe"] and task["init_recipe"] == item["init"]
                and structural_model(task["model"]) == structural_model(specs[mid])
                and not task.get("resume_checkpoint_sha256") and task["seed"] == 2026112011
                and result["source_identity"] == task["source_identity"] and result["model_id"] == mid
                and task["source_identity"]["data_manifest_sha256"] == dataset
                and task["target_tokens"] == verdict["tokens"] == result["training"]["tokens"] == 12582912
                and valid["split"] == "selection" and valid["tokens"] == 16384 and valid["status"] == "completed"
                and valid["state_policy"].startswith("fixed article windows from cold state") and math.isfinite(valid["nll"]),
                f"Invalid formal endpoint {task_path}")
        config = task["model"].get("config", {})
        support = config.get(config.get("allocation", "")+"_support_policy", "strict") if config.get("allocation") in ("shannon","pool") else None
        item["legacyB"] = dict(seed=task["seed"], batch=task["batch_size"], lr=task["lr"], steps=verdict["steps"],
                               device=result["device"].split(":")[0], tokens=verdict["tokens"], evalTokens=valid["tokens"],
                               nll=valid["nll"], support=support, task=evidence_path(task_path), taskSHA=fp,
                               result=evidence_path(entry["result_path"]), resultSHA=result_sha,
                               receipt=evidence_path(entry["receipt_path"]))
        completed += 1
    require(completed == status["b_formal"]["completed"], "Formal endpoint count differs from project status")
    return ledger["production_sha256"]


def add_segment_results(area, items, production):
    index = json.loads((area/"models.json").read_bytes())
    status = json.loads((area/"status.json").read_bytes())
    ledger = json.loads((area/"dispatch.json").read_bytes())
    require(status["production_sha256"] == production, "Calibration belongs to another production batch")
    total = 0
    for binding, endpoints in ledger["endpoints"].items():
        spec = checked(area/"specs"/(binding+".json"), binding)
        mid = spec["model"]
        for key, row in endpoints.items():
            path = area/"published"/binding/(key+".json")
            published = json.loads(path.read_bytes())
            case = spec["cases"][row["case"]]
            require(published["endpoint"] == row and published["binding"] == binding and published["plan"] == row["plan"]
                    and spec["production_sha256"] == production and mid == row["model"]
                    and key == f'{row["case"]}@{row["tokens"]}' and row["batch"] == case["batch"]
                    and row["world"] == case["ranks"] and case["task"].endswith("-s"+str(row["seed"]))
                    and (row["tokens"] == case["target"] or row["tokens"] in case["milestones"])
                    and row["selection_tokens"] == 16384 and math.isfinite(row["nll"]), f"Invalid segment endpoint {path}")
            items[mid].setdefault("segments", []).append(dict(case=row["case"], seed=row["seed"], batch=row["batch"],
                ranks=row["world"], tokens=row["tokens"], nll=row["nll"], path=evidence_path(path),
                current=binding == index[mid]["binding"]))
            total += 1
    require(total == status["endpoints"], "Calibration endpoint count differs from project status")
    return len(ledger.get("confirmation_results", {}))


def build(area, foundation):
    # The catalog helper imports torch. Graph reconstruction uses only host metadata.
    os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")
    sys.path[:0] = [str(ROOT), str(foundation)]
    from pilotlab.catalog3 import effective_model_identity
    from tide import ModelConfig, topology, topology_hb
    graph_hashes = {Path(m.__file__).name: digest(Path(m.__file__).read_bytes()) for m in (topology, topology_hb)}
    campaign = area/"campaign/campaign"
    snapshot = json.loads((area/"science-snapshot.json").read_bytes())["files"]
    audit = checked(campaign/"stage-a-report.json", snapshot["stage-a-report.json"])
    require(audit["status"] == "passed" and not audit["blocking_reasons"], "Stage A gate has not passed")
    catalog = checked(campaign/"control-catalog.json", snapshot["control-catalog.json"])
    inputs = checked(campaign/"original-inputs.json", snapshot["original-inputs.json"])
    subjects = {}
    for plan in ("primary_plan", "deferred_plan"):
        for spec in bound(inputs[plan])["subjects"]:
            require(spec["id"] not in subjects, "Duplicate subject plan")
            subjects[spec["id"]] = (spec, plan)
    controls = {r["id"]:r["model"] for r in catalog["models"]}
    require(len(subjects) == audit["eligible_subject_count"] == 344 and len(controls) == 122
            and set(subjects).isdisjoint(controls)
            and set(subjects) | set(controls) == set(audit["eligible_models"]) == set(audit["selected"]),
            "Stage A model inventory differs")
    matches = {k:{} for k in subjects}
    for r in audit["matches"]:
        refs = matches[r["subject_id"]]
        require(r["qualified"] and r["control_id"] in controls and r["kind"] not in refs,
                "Invalid control relationship")
        refs[r["kind"]] = r["control_id"]
    require(all(set(v) == set(MATCHES) for v in matches.values()), "Missing control relationship")
    refs = {(r["task_path"], r["result_path"]):r for r in audit["evidence"]}
    rows, baselines, graphs, graph_by_key = [], {}, [], {}
    datasets = set()
    for mid, choice in sorted(audit["selected"].items()):
        entry, plan = subjects[mid] if mid in subjects else (None, None)
        spec = entry["model"] if entry else controls[mid]
        stages = {p:phase_rows(mid, p, choice, refs, spec, graph_hashes) for p in PHASES}
        for seeds in stages.values():
            for seed in seeds:
                datasets.add(seed.pop("data"))
                require(seed.pop("precision") == "fp32" and seed.pop("length") == 128, "Unexpected training protocol")
        activity = choice["activity"]
        signed = audit["measured_activity"][mid]
        for k in ("active_ratio", "mean_active_backbone_parameters", "backbone_total_parameters", "measured_external_tokens"):
            require(activity[k] == signed[k], f"Activity differs from audit: {mid}")
        item = dict(id=mid, recipe=choice["recipe_id"], init=choice["init_recipe"], stages=stages,
                    nll=[mean(x["nll"] for x in stages[p]) for p in PHASES],
                    total=activity["whole_model_parameters"], vocab=activity["vocabulary_parameters"],
                    backbone=activity["backbone_total_parameters"], active=activity["mean_active_backbone_parameters"],
                    activeRatio=activity["active_ratio"], samples=activity["measured_external_tokens"])
        if not entry:
            baselines[mid] = {**item, "spec":spec}
            continue
        identity = effective_model_identity(spec)
        # Reconstruct the frozen mathematical identity, including ownership, edges, delays and clocks.
        key = digest(json.dumps(identity, sort_keys=True, separators=(",", ":")).encode())
        require(key == entry["model_key"], f"Effective semantic identity differs: {mid}")
        graph = topology.build_topology(ModelConfig.from_dict(copy.deepcopy(spec["config"])).topology)
        encoded = encode_graph(graph)
        require([tuple((e[0], e[1], e[3], e[2])) for e in encoded["edges"]] == list(identity["edges"]),
                f"Edge reconstruction differs: {mid}")
        graph_key = digest(compact(encoded).encode())
        if graph_key not in graph_by_key:
            graph_by_key[graph_key] = len(graphs)
            graphs.append(encoded)
        work = [r["work"] for r in stages["a3"]]
        totals = {k:sum(r[k] for r in work) for k in ("slots", "candidates", "full", "positive", "tokens")}
        require(totals["tokens"] == item["samples"] and math.isclose(
            sum(r["tokens"]*r["active"] for r in work)/totals["tokens"], item["active"], rel_tol=1e-12),
            f"Seed samples disagree with gate: {mid}")
        rows.append({**item, "group":entry["group"], "variant":entry["coverage_variant"],
                     "cohort":"supplement" if entry.get("cohort") == "low_activity_supplement" else "primary",
                     "dispatchGroup":plan, "modelKey":key, "graph":graph_by_key[graph_key],
                     "config":spec["config"], "clocks":identity["clocks"], "readout":identity["readout_policy"],
                     "ownership":identity["ownership"],
                     "ffn":identity["ffn_width"], "kv":identity.get("kv_width"), "budget":identity["budget"],
                     "fixedRegions":[k for k, fixed in enumerate(identity["fixed_regions"]) if fixed],
                     "always":activity.get("always_active_backbone_parameters"), "work":totals, "controls":matches[mid]})
    require(len(datasets) == 1, "Multiple evaluation data manifests")
    dataset = datasets.pop()
    items = {**baselines, **{r["id"]:r for r in rows}}
    specs = {**controls, **{k:e["model"] for k,(e,_) in subjects.items()}}
    production = add_formal_results(area, items, specs, dataset)
    confirmed = add_segment_results(area.parents[1]/"r3-calibration-20261130", items, production)
    return dict(subjects=sorted(rows, key=lambda x:(x["nll"][2], x["id"])), controls=baselines, graphs=graphs,
                auditSHA=snapshot["stage-a-report.json"], datasetSHA=dataset, segmentedConfirmed=confirmed,
                audit=evidence_path(campaign/"stage-a-report.json"), topologySHA=graph_hashes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--control", type=Path, default=ROOT/".local/modelarts-r3/control")
    parser.add_argument("--foundation-src", type=Path, default=ROOT.parent/"graph-execution-foundation/src")
    parser.add_argument("--output", type=Path, default=ROOT/"docs/reports/r3-stage-a-subjects.html")
    args = parser.parse_args()
    output = args.output.resolve()
    data = build(args.control.resolve(), args.foundation_src.resolve())
    data["repo"] = os.path.relpath(ROOT, output.parent) + "/"
    template = (ROOT/"scripts/templates/r3_subjects.html").read_text()
    contents = template.replace("__SUBJECT_DATA__", compact(data).replace("<", r"\u003c"))
    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", dir=output.parent, delete=False, encoding="utf-8") as f:
        f.write(contents)
        tmp = Path(f.name)
    tmp.chmod(0o644)
    tmp.replace(output)
    print(f'{len(data["subjects"])} subjects, {len(data["controls"])} controls, {len(data["graphs"])} topologies · {output}')


if __name__ == "__main__":
    main()
