"""Freeze and qualify a foundation change from the original two development parents."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

from r3_efs.assets import put, read, sha
from r3_efs.export import inventory
from r3_window_target import link_object
from r3_window_worker import MI, SCREEN, digest, require, validate_result, wire

HERE = Path(__file__).resolve().parent
MODEL = "multiscale_timed-d256-x_reverse-mixed9-e7d7132220"
FILES = ("scaled_arithmetic.py", "weighted_mean.py")
V5 = "81b104e1b651d7900c06124b8ad16c987a9239838b2a44d5b376eb36bf02d37f"


def source_digest(identity):
    return hashlib.sha256(wire(identity).rstrip(b"\n")).hexdigest()


def prepare(kit, foundation, revision, dest):
    """Build a narrow local release. Publish only after every source and parent is verified."""
    src = kit / "source/releases/r3-efs-v5"
    run = kit / "run"
    plan = read(kit / "window.json")
    original = read(src / "release.json")
    require(sha(src / "release.json") == plan["source_release"] == V5, "unexpected parent release")
    require(sha(src / "study.json") == original["files"]["study.json"]["sha256"]
            and sha(kit / "window.json") == sha(run / "window.json")
            == read(run / "window-state.json")["plan_sha256"], "parent study or window changed")
    old_study = read(src / "study.json")
    row = old_study["models"][MODEL]
    old = row["binding"]
    spec_path = src / "specs" / (old + ".json")
    require(sha(spec_path) == old and not row.get("development_binding"), "different parent model")
    spec = read(spec_path)
    old_source = spec["source"]
    base_path = src / "payload/bases" / old_source
    require(sha(base_path / "base.json") == spec["source_manifest"], "different parent base")
    base = read(base_path / "base.json")
    commit = subprocess.check_output(["git", "-C", foundation, "rev-parse", "--verify", revision + "^{commit}"],
                                     text=True).strip()
    changes = {f"foundation/src/tide/{n}": subprocess.check_output(
        ["git", "-C", foundation, "show", f"{commit}:src/tide/{n}"]) for n in FILES}
    changes = {name: body for name, body in changes.items()
               if hashlib.sha256(body).hexdigest() != base["files"][name]["sha256"]}
    require(changes, "unchanged foundation")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        temp = Path(tmp) / "prepared"
        rel = temp / "release"
        rel.mkdir(parents=True)
        for file in sorted((src / "worker").glob("*.py")):
            require(sha(file) == original["files"]["worker/" + file.name]["sha256"], "changed parent worker")
            target = rel / "worker" / file.name
            target.parent.mkdir(exist_ok=True)
            selected = HERE / file.name if file.name in ("tide_worker_profile.py", "tide_segmented_worker.py") else file
            shutil.copyfile(selected, target)
        # The offline release removed the old cloud upload/relay workers.
        spec["bundle"] = {n: sha(rel / "worker" / n) for n in (*spec["bundle"], "tide_worker_profile.py")
                          if (rel / "worker" / n).is_file()}
        inputs = {}
        for task in spec["tasks"].values():
            ident = task["source_identity"]
            require(source_digest(ident) == old_source, "task and base identities differ")
            by_name = {base["paths"][p]: p for p in ident["source_files"]}
            for name, body in changes.items():
                p = by_name[name]
                require(ident["source_files"][p] == base["files"][name]["sha256"], "different producer file")
                ident["source_files"][p] = hashlib.sha256(body).hexdigest()
        new_source = source_digest(next(iter(spec["tasks"].values()))["source_identity"])
        require(all(source_digest(t["source_identity"]) == new_source for t in spec["tasks"].values()),
                "mixed foundation identities")
        new_base = rel / "payload/bases" / new_source
        shutil.copytree(base_path, new_base)
        for name, record in base["files"].items():
            f = new_base / name
            if f.is_file():
                require(sha(f) == record["sha256"] and f.stat().st_size == record["size"], "changed base file")
            else:
                inputs[record["sha256"]] = dict(size=record["size"], roles=["data"])
        for name, body in changes.items():
            (new_base / name).write_bytes(body)
            base["files"][name] = dict(size=len(body), sha256=hashlib.sha256(body).hexdigest())
        base["identity"] = new_source
        put(new_base / "base.json", base)
        spec.update(source=new_source, source_manifest=sha(new_base / "base.json"))
        parents = {}
        orders = {j["id"]: j for j in plan["tasks"]}
        ctrl = read(run / "controller.json")["tasks"]
        bodies = {}
        for seed in range(2):
            name = f"prefix-{old[:12]}-s{seed}-prefix"
            receipt = run / "jobs" / name / "result.json"
            result = validate_result(run, orders[name], src)
            require(ctrl[name]["state"] == "accepted" and ctrl[name]["result_sha256"] == sha(receipt)
                    and result["tokens"] == MI and result["binding"] == old
                    and result["run_generation"] == ctrl[name]["generation"], "unaccepted parent")
            part = result["checkpoints"][0]
            producer = result["records"]["prefix.json"]["checkpoint"]
            h = part["sha256"]
            parent = {**producer, "path": "objects/" + h + ".pt", "size": part["size"], "tokens": MI}
            source = run / part["path"]
            bodies[h] = source
            inputs[h] = dict(size=part["size"], roles=["foundation_parent"])
            parents[str(result["seed"])] = dict(checkpoint=h, state=part["state_sha256"], receipt=sha(receipt))
            spec["parents"][str(result["seed"])] = parent
            task = spec["tasks"][producer["task_id"]]
            task["foundation_parent"] = dict(source=old_source, state_sha256=part["state_sha256"], tokens=MI)
            for c in spec["cases"].values():
                if c.get("prefix_case") == f"s{seed}-prefix":
                    del c["prefix_case"]
                    c["parent"] = parent
            del spec["cases"][f"s{seed}-prefix"]
        b = digest(spec)
        put(rel / "specs" / (b + ".json"), spec)
        new_row = {**row, "source": new_source, "binding": b, "parents": spec["parents"]}
        fork = dict(schema="tide-r3-foundation-fork/v1", model=MODEL, producer_release=V5,
                    old_binding=old, old_source=old_source, source=new_source, binding=b, revision=commit,
                    changed_files={n: base["files"][n]["sha256"] for n in changes}, parents=parents)
        put(rel / "foundation-fork.json", fork)
        put(rel / "study.json", {"models": {MODEL: new_row}, "endpoints": {}, "paused": {}})
        put(rel / "objects.json", inputs)
        put(rel / "release.json", dict(schema="tide-r3-foundation-window/v1", production=plan["production"],
                                       files=inventory(rel)))
        objects = temp / "objects"
        objects.mkdir()
        for h, rec in inputs.items():
            f = bodies.get(h, kit / "objects/sha256" / h)
            require(f.stat().st_size == rec["size"] and sha(f) == h, "bad foundation window input " + h)
            link_object(f, objects / h, h)
        tasks = []
        for seed in range(2):
            case = f"s{seed}-g64r4"
            order = orders[f"screen-{old[:12]}-{case}"]
            job = dict(order, id=f"screen-{b[:12]}-{case}", binding=b, prefix_job=None, dependencies=[],
                       input_checkpoints=[spec["cases"][case]["parent"]["sha256"]], priority=seed)
            if seed == 0:
                job["verify_restart_after_updates"] = 4
            else:
                job["after_acceptance"] = [tasks[0]["id"]]
            tasks.append(job)
        put(temp / "window.json", dict(schema=plan["schema"], source_release=sha(rel / "release.json"),
            stop_condition="selected_tasks_terminal", review_after_seconds=plan["review_after_seconds"],
            image_config=plan["image_config"], devices=4, tasks=tasks, production=plan["production"],
            objects={h: r["size"] for h,r in inputs.items()}))
        if dest.exists():
            require(sha(dest / "window.json") == sha(temp / "window.json"), "different existing validation")
        else:
            temp.rename(dest)
    return fork


def rebind_budget_table(table, old, new, spec):
    # Live admission indexes its per-task budget by the content-addressed model binding.
    # The two original single-rank parents are now immutable direct inputs.
    with table.open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        columns, rows = reader.fieldnames, list(reader)
    with table.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            if row["model"] == MODEL:
                task = row["task"]
                if task.startswith("seg/" + old + "/"):
                    case = task.rsplit("/", 1)[1].split("@")[0]
                    if case not in spec["cases"]:
                        continue
                    row["task"] = task.replace(old, new)
                    row["dependency"] = row["dependency"].replace(old, new)
                    if row["stage"] == "screen":
                        row["dependency"] = spec["cases"][case]["parent"]["sha256"]
            writer.writerow(row)


def install_validated(stage, data, catalog, directory):
    """Attach the exact measured implementation and small receipts to the field release."""
    from r3_window_recovery_proof import verify_restart
    from r3_window_run import timing_placement

    root = directory.resolve(strict=True)
    rel, run = root / "release", root / "run"
    manifest = read(root / "window.json")
    require(sha(run / "window.json") == sha(root / "window.json") == read(run / "window-state.json")["plan_sha256"]
            and manifest["source_release"] == sha(rel / "release.json"), "different verification window")
    for n, rec in read(rel / "release.json")["files"].items():
        require(sha(rel / n) == rec["sha256"], "changed verified release file " + n)
    fork = read(rel / "foundation-fork.json")
    require(fork["model"] == MODEL and fork["producer_release"] == V5
            and data["models"][MODEL]["binding"] == fork["old_binding"], "different fork ancestor")
    spec = read(rel / "specs" / (fork["binding"] + ".json"))
    require(digest(spec) == fork["binding"] and spec["source"] == fork["source"], "different qualified binding")
    results, observations, restart = [], [], None
    accepted = read(run / "controller.json")["tasks"]
    for job in manifest["tasks"]:
        v = validate_result(run, job, rel)
        receipt = run / "jobs" / job["id"] / "result.json"
        h = sha(receipt)
        require(accepted[job["id"]]["state"] == "accepted" and accepted[job["id"]]["result_sha256"] == h
                and v["run_generation"] == accepted[job["id"]]["generation"] and v["tokens"] == SCREEN,
                "incomplete foundation screening")
        result = stage / "window/foundation" / (h + ".json")
        result.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(receipt, result)
        results.append(h)
        placement = timing_placement(run, job, accepted[job["id"]])
        if job.get("verify_restart_after_updates"):
            restart = verify_restart(root, job, v)
            earlier = {}
            for group in restart["generations"][:-1]:
                g = group["generation"]
                path = run / "attempts" / job["id"] / f"g{g}" / "attempt.json"
                if path.is_file():
                    attempt = read(path)
                    require(attempt["task"] == job["id"] and attempt["generation"] == g,
                            "different generation in the earlier device samples")
                    earlier[str(g)] = timing_placement(run, job, attempt)
            placement["earlier_generations"] = earlier
        observations.append(dict(task=job["id"], model=MODEL, case=job["case"], mode=job["mode"],
                                 batch=job["batch"], ranks=job["ranks"], threads=job["threads_per_rank"],
                                 binding=fork["binding"], result_sha256=h, measurement=v["measurements"],
                                 placement=placement))
    require(len(results) == 2 and len({j["seed"] for j in manifest["tasks"]}) == 2 and restart,
            "missing paired seeds or four-rank restart")
    old, new = fork["old_binding"], fork["binding"]
    shutil.copytree(rel / "payload/bases" / fork["source"], stage / "payload/bases" / fork["source"])
    shutil.copyfile(rel / "specs" / (new + ".json"), stage / "specs" / (new + ".json"))
    for name in spec["bundle"]:
        require(sha(stage / "worker" / name) == spec["bundle"][name], "field worker differs from local fork: " + name)
    data["models"][MODEL] = read(rel / "study.json")["models"][MODEL]
    data["endpoints"].pop(old, None)
    for k in ("paused", "warm_starts"):
        data[k] = {n:v for n,v in data[k].items() if not n.startswith(old + "/")}
    rebind_budget_table(stage / "baseline-tasks.csv", old, new, spec)
    inputs = read(rel / "objects.json")
    for h in (v["checkpoint"] for v in fork["parents"].values()):
        catalog[h] = inputs[h]
    put(stage / "foundation-fork.json", {**fork, "local_screen_results": results, "restart_proof": restart,
                                         "validation_release": manifest["source_release"]})
    return {h: root / "objects" / h for h in inputs}, observations


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--kit", required=True, type=Path)
    p.add_argument("--foundation", required=True, type=Path)
    p.add_argument("--revision", required=True)
    p.add_argument("--output", required=True, type=Path)
    a = p.parse_args()
    print(json.dumps(prepare(a.kit.resolve(), a.foundation.resolve(), a.revision, a.output.resolve()), indent=2))
