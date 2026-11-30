"""Freeze the R3 worker bundle and register independently schedulable Guiyang allocations."""

from __future__ import annotations

import argparse
import concurrent.futures
import fcntl
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

from tide_portable import read, require, sha, write

REPO = Path(os.environ.get("TIDE_CLOUD_PROJECT_ROOT", Path(__file__).resolve().parents[1])).resolve()
MAFLOW = Path(shutil.which("maflow") or Path.home() / ".local/bin/maflow").resolve(strict=True)
sys.path.insert(0, str(MAFLOW.parent))
from ma_locations import target_context
from ma_obs import Store
import job_registry
from ma_jobs import detail, job_prefix
from ma_job_cli import specs

PREFIX = "tide-learning-lab/production/r3-20261128"
RETENTION_KEY = PREFIX + "/control/allocation-retention.json"
CONSOLIDATION_KEY = PREFIX + "/control/allocation-consolidation.json"
PROJECT = "tide-learning-lab-c1dd49b83311"
NAMES = ["tide-r3-20261128-1", "tide-r3-20261128-2"]
BOARDS = 8
FLAVORS = {boards: f"modelarts.pool.visual.{2 * boards}xlarge" for boards in (1, 2, 4, 8)}


def stage_a_only(area, production):
    path = area / "execution-scope.json"
    if not path.is_file():
        return False
    scope = read(path)
    require(scope["schema"] == "tide-r3-execution-scope/v1" and scope["production_sha256"] == production
            and scope["stage"] in ("a", "all"), "execution scope differs from this R3 production")
    return scope["stage"] == "a"


def set_execution_stage(area, stage):
    path = area / "execution-scope.json"
    binding = sha(area / "payload/production.json")
    require(read(area / "local-execution.json")["production_sha256"] == binding, "different local campaign")
    scope = {"schema":"tide-r3-execution-scope/v1","production_sha256":binding,"stage":stage,"created":time.time()}
    if path.is_file() and stage_a_only(area, binding) == (stage == "a"):
        scope = read(path)
    write(path, scope)
    east = Store.named("east")
    key = PREFIX + "/control/execution-scope.json"
    body = wire(scope)
    east.put_bytes(key, body, overwrite=True)
    require(east.get_bytes(key) == body, "East execution scope differs")
    return scope


def local_npu_enabled():
    control = REPO / ".local/modelarts-r3/control"
    path = control / "local-placement.json"
    if not path.exists():
        return False
    policy = read(path)
    require(policy["production_sha256"] == sha(control / "payload/production.json"), "different R3 placement policy")
    return "npu" in policy["local_backends"]


def consolidation_policy(area, binding):
    path = area / "consolidation/plan.json"
    if not path.is_file():
        return None
    policy = read(path)
    require(policy["schema"] == "tide-r3-allocation-consolidation/v1" and
            policy["production_sha256"] == binding and len(policy["keep"]) == 1 and
            not (policy["keep"].keys() & policy["retire"].keys()), "invalid consolidation plan")
    for name, allocation in {**policy["keep"], **policy["retire"]}.items():
        require(read(area / "allocations" / name / "submitted.json")["id"] == allocation,
                "consolidation refers to a different allocation")
    return policy


def object_key(digest):
    return PREFIX + "/objects/sha256/" + digest


def allocation_boards(area, name, original):
    release = area / "allocations" / name / "payload/production.json"
    return (read(release) if release.is_file() else original)["boards_per_job"]


def wire(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()


def freeze(area, runq_manifest):
    budget = read(REPO / ".local/pilot-r3/budget.json")
    release = read(runq_manifest)
    files = [REPO / "scripts" / name for name in ("tide_cloud_node.py", "tide_batch.py", "tide_portable.py")]
    files.append(REPO / "pilotlab/runtime_migration3.py")
    payload = area / "payload"
    require((payload / "bases").is_dir(), "prepare the original frozen model and data manifests first")
    meta = payload / "production.json"
    remaining = budget["max_device_seconds"] - budget["device_seconds"]
    if meta.exists():
        previous = read(meta)
        require(release["sha256"] == previous["runq_sha256"] and all(
            sha(payload / name) == h for name, h in previous["files"].items()), "already frozen payload changed")
        return previous
    for p in files:
        shutil.copyfile(p, payload / p.name)
    src = {f.relative_to(payload).as_posix(): sha(f) for f in sorted(payload.rglob("*")) if f.is_file()}
    # Both independent ceilings combined fit the entire unspent campaign budget.
    # Use whole platform hours, including its automatic coarse-grained stop.
    hours = int(remaining // (len(NAMES) * BOARDS * 3600))
    require(hours > 0, "campaign has no allocatable node hours")
    spec = {"schema": "tide-cloud-production/v1", "project": PROJECT, "jobs": NAMES,
            "boards_per_job": BOARDS, "region": "guiyang", "spec": "r3-node8",
            "runq_commit": release["commit"], "runq_sha256": release["sha256"], "files": src,
            "deadline_unix": budget["deadline_unix"], "remaining_device_seconds": remaining,
            "run_seconds": hours * 3600, "queue_seconds": max(1, int(budget["deadline_unix"] - time.time())),
            "initial_tasks_sha256": sha(area / "initial-tasks.json"), "data_objects_sha256": sha(area / "data-objects.json")}
    write(meta, spec)
    return spec


def allocation(area, spec, release, name, payload=None):
    path = area / "allocations" / name
    path.mkdir(parents=True, exist_ok=True)
    with target_context("guiyang"):
        store, east = Store.named("guiyang"), Store.named("east")
        opts = [sys.executable, "-B", str(MAFLOW), "job", "submit", "--json", "--target", "guiyang", "--spec", spec["spec"],
                "--nodes", "1", "--name", name, "--for", str(spec["run_seconds"]), "--queue", str(spec["queue_seconds"]),
                "--runq-manifest", str(release), "--payload", str(payload or area / "payload")]
        program = ["--", "python3", "-B", "-u", "tide_cloud_node.py", "serve"]
        def run(options):
            c = subprocess.run(opts + options + program, capture_output=True, text=True)
            if c.returncode:
                raise RuntimeError(name + " " + (c.stderr or c.stdout)[-2500:])
            return json.loads(c.stdout)
        if not (path / "preview.json").exists():
            write(path / "preview.json", run(["--dry-run"]))
        preview = read(path / "preview.json")
        require(preview["spec"] == spec["spec"] and preview["nodes"] == 1
                and preview["flavor_id"] == FLAVORS[spec["boards_per_job"]]
                and preview["pool_id"] == spec.get("pool_id", preview["pool_id"]),
                "allocation preview differs from the frozen pool or board count")
        submitted = path / "submitted.json"
        if not submitted.exists():
            receipt = run([])
            require(receipt.get("id") or receipt.get("job_id") or receipt.get("submitted"), str(receipt))
            write(submitted, receipt)
        response = read(submitted)
        resource = detail(response["id"], name)["spec"]["resource"]
        require(resource["flavor_id"] == preview["flavor_id"] and resource["pool_id"] == preview["pool_id"]
                and resource["total_accelerator_num"] == 2 * spec["boards_per_job"] and resource["node_count"] == 1,
                "platform granted a different allocation")
        prepared = job_registry.prepared(name, store)
        require(prepared is not None, "platform receipt missing its frozen job manifest")
        m = prepared["manifest"]
        require(m["nodes"] == 1 and m["runq"]["sha256"] == spec["runq_sha256"] and m["name"] == name,
                "unexpected platform allocation")
        write(path / "runtime-allocation.json", m)
        store.put_file(job_prefix(name) + "/inputs/runtime-allocation.json", path / "runtime-allocation.json")
        for p in (path / "preview.json", submitted, path / "runtime-allocation.json"):
            east.put_file(PREFIX + "/allocations/" + name + "/" + p.name, p)
        return read(submitted)["id"], m


def registered_jobs(area, original):
    """Publish the local registration last. A partially submitted node cannot take work."""
    names = list(original["jobs"])
    binding = sha(area / "payload/production.json")
    for path in sorted((area / "allocations").glob("*/registration.json")):
        rec = read(path)
        require(rec["name"] == path.parent.name and rec["production_sha256"] == binding
                and rec["job_id"] == read(path.parent / "submitted.json")["id"]
                and rec["manifest_sha256"] == sha(path.parent / "runtime-allocation.json")
                and rec["release_sha256"] == sha(path.parent / "payload/production.json")
                and rec["name"] not in names, "invalid allocation registration: " + str(path))
        names.append(rec["name"])
    return names


def validate_retention(policy, binding):
    require(isinstance(policy, dict) and policy.get("schema") == "tide-allocation-retention/v1"
            and policy.get("production_sha256") == binding, "retention belongs to another campaign")
    jobs = policy.get("jobs")
    require(isinstance(jobs, dict) and all(isinstance(name, str) and name and isinstance(job_id, str) and job_id
            for name, job_id in jobs.items()) and len(set(jobs.values())) == len(jobs),
            "invalid retained allocation identities")


def set_retention(area, job_ids):
    spec = area / "payload/production.json"
    binding = sha(spec)
    jobs = {}
    for name in registered_jobs(area, read(spec)):
        receipt = area / "allocations" / name / "submitted.json"
        if receipt.is_file() and (job_id := read(receipt)["id"]) in job_ids:
            jobs[name] = job_id
    require(len(set(job_ids)) == len(job_ids) and set(jobs.values()) == set(job_ids),
            "each platform ID must identify a distinct registered allocation")
    policy = {"schema": "tide-allocation-retention/v1", "production_sha256": binding,
              "updated_unix": time.time(), "jobs": jobs}
    validate_retention(policy, binding)
    east = Store.named("east")
    body = wire(policy)
    east.put_bytes(RETENTION_KEY, body, overwrite=True)
    require(east.get_bytes(RETENTION_KEY) == body, "East retention readback differs")
    write(area / "allocation-retention.json", policy)
    return policy


def add_allocations(area, release, names, spec_name=None, boards=None):
    original = freeze(area, release)
    require(len(names) == len(set(names)) and all(re.fullmatch(r"tide-r3-[a-z0-9-]{1,52}", n)
            and n not in original["jobs"] for n in names), "invalid or repeated extension name")
    with (area / "allocations/register.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        roster = registered_jobs(area, original)
        snapshot = read(area / "status.json")
        budget = snapshot["physical_budget"]
        reference_job = read(area / "allocations" / original["jobs"][0] / "runtime-allocation.json")
        alias = spec_name or original["spec"]
        available, _ = specs("guiyang")
        require(alias in available, "unknown Guiyang allocation spec: " + alias)
        flavor = available[alias]["flavor_id"]
        width = next((n for n, f in FLAVORS.items() if f == flavor), None)
        require(width and (boards is None or width == boards), "flavor differs from requested board count")
        pool_id = available[alias]["pool_id"]
        active_width = sum(allocation_boards(area, name, original) for name in roster
                           if not snapshot["nodes"].get(name, {}).get("terminal"))
        total_width = active_width + width * len(set(names) - set(roster))
        hours = int(min(budget["remaining_device_seconds"] / max(1, total_width),
                        original["deadline_unix"] - time.time()) // 3600)
        def submit(name):
            folder = area / "allocations" / name
            payload = folder / "payload"
            marker = folder / "registration.json"
            if marker.is_file():
                if spec_name or boards:
                    previous = read(payload / "production.json")
                    require(previous["spec"] == alias and previous["boards_per_job"] == width,
                            "name already registered for another allocation shape")
                return read(marker)
            if not (payload / "production.json").is_file():
                require(hours > 0, "no remaining whole platform hour")
                shutil.copytree(area / "payload", payload, dirs_exist_ok=True,
                                ignore=shutil.ignore_patterns("production.json"))
                spec = {**original, "jobs":[name], "parent_production_sha256":sha(area / "payload/production.json"),
                        "spec":alias, "boards_per_job":width, "platform_flavor":flavor, "pool_id":pool_id,
                        "run_seconds":hours * 3600, "queue_seconds":max(1, int(original["deadline_unix"]-time.time()))}
                write(payload / "production.json", spec)
            spec = read(payload / "production.json")
            if spec_name or boards:
                require(spec["spec"] == alias and spec["boards_per_job"] == width,
                        "pending release has a different allocation shape")
            require(spec["parent_production_sha256"] == sha(area / "payload/production.json")
                    and spec["jobs"] == [name] and spec["files"] == original["files"]
                    and all(sha(payload / file) == digest for file, digest in spec["files"].items()),
                    "extension has different scientific inputs")
            jid, manifest = allocation(area, spec, release, name, payload)
            require(all(manifest[k] == reference_job[k] for k in ("image_digest", "region", "workspace", "queue_mode"))
                    and manifest["run_seconds"] == spec["run_seconds"], "allocation image, region or lease differs")
            rec = {"schema":"tide-r3-allocation/v1", "name":name, "job_id":jid,
                   "production_sha256":spec["parent_production_sha256"], "release_sha256":sha(payload / "production.json"),
                   "manifest_sha256":sha(folder / "runtime-allocation.json"), "run_seconds":spec["run_seconds"]}
            east = Store.named("east")
            prefix = PREFIX + "/allocations/" + name + "/"
            east.put_file(prefix + "production.json", payload / "production.json")
            east.put_bytes(prefix + "registration.json", wire(rec))
            write(marker, rec)
            return rec
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(names)) as pool:
            for rec in pool.map(submit, names):
                print(json.dumps(rec), flush=True)


def provision(area, release):
    spec = freeze(area, release)
    east = Store.named("east")
    for p in (area / "initial-tasks.json", area / "data-objects.json", area / "payload/production.json"):
        east.put_file(PREFIX + "/control/" + p.name, p)
    # Keep a reconstructible standalone worker bundle in the authoritative region.
    from ma_batch_files import package
    archive = area / "worker-bundle.tgz"
    if not archive.exists():
        tmp = archive.with_suffix(".partial")
        tmp.unlink(missing_ok=True)
        package(area / "payload", tmp, pin_runq=True, runq_manifest=release)
        tmp.rename(archive)
    h = sha(archive)
    east.put_file(PREFIX + "/control/worker-bundle-" + h + ".tgz", archive, sha256=h)
    errors = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(NAMES)) as pool:
        for task in concurrent.futures.as_completed([pool.submit(allocation, area, spec, release, name) for name in NAMES]):
            try:
                task.result()
            except Exception as exc:
                errors.append(str(exc))
    if errors:
        raise RuntimeError("\n".join(errors))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--control", required=True, type=Path)
    cli.add_argument("--runq-manifest", type=Path)
    action = cli.add_mutually_exclusive_group()
    action.add_argument("--execution-stage", choices=("a","all"), help="set the local R3 dispatch scope")
    action.add_argument("--freeze-only", action="store_true")
    action.add_argument("--add", nargs="+", metavar="JOB", help="Register additional independent allocations")
    action.add_argument("--retain-only", nargs="+", metavar="PLATFORM_ID",
                        help="Replace the set of allocations held through idle queues and scientific completion")
    action.add_argument("--clear-retention", action="store_true", help="Restore ordinary automatic release for all jobs")
    cli.add_argument("--spec", help="Guiyang maflow spec for additional allocations")
    cli.add_argument("--boards", type=int, choices=sorted(FLAVORS), help="Check physical boards per additional job")
    args = cli.parse_args()
    if args.execution_stage:
        print(json.dumps(set_execution_stage(args.control.resolve(), args.execution_stage)))
    elif args.retain_only or args.clear_retention:
        print(json.dumps(set_retention(args.control.resolve(), args.retain_only or []), ensure_ascii=False))
    elif args.runq_manifest is None:
        cli.error("--runq-manifest is required for provisioning or freezing")
    elif args.add:
        add_allocations(args.control.resolve(), args.runq_manifest.resolve(), args.add, args.spec, args.boards)
    elif args.freeze_only:
        print(json.dumps(freeze(args.control.resolve(), args.runq_manifest.resolve()), ensure_ascii=False))
    else:
        provision(args.control.resolve(), args.runq_manifest.resolve())
