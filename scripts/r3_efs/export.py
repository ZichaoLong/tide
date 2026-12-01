"""Reproduce the offline R3 handoff from the sealed source campaign."""

import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import sys
import tarfile
import tempfile

TOOLS = Path(__file__).resolve().parents[1]
REPO = TOOLS.parent
sys.path[:0] = [str(TOOLS), str(REPO)]
from r3_efs.assets import IMAGE_DIGEST, IMAGE_NAME, Objects, put, read, retained, sha
from pilotlab import runtime_migration3 as migration
from pilotlab.scheduler3 import evaluation_bound
from tide_calibration_plan import FILES, FORMAL, MI, raw, digest
from tide_portable import require

VERSION = "r3-efs-v4"
V1 = "858abb6e10f521170a41f89b7c1ccb9ba193400ed0388d8924f5b2b0b09cead1"
V2 = "476f7c871c43a51e13047137a785c7764d27eb6ec3f67d3a2dd222529ad125fe"
V3 = "b6c7cd96498e4bc31aad914f6bbf9c97b3c6eb38ebbb512de0139ff62c2d9b3e"
FROZEN_WORKER = "fbe66a85b65cad0dc9cc1132efdff3930485fa793f5a09e8f97f60c7e0361a69"


class Evidence:
    def __init__(self, release):
        self.home = release / "audit"
        self.paths = {}
        self.seen = set()

    def add(self, path, expected=None):
        path = Path(path)
        key = str(path.resolve())
        h = self.paths.get(key)
        if h is None:
            h = sha(path)
            if h not in self.seen:
                dest = self.home / "by-sha" / h
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(path, dest)
                self.seen.add(h)
            self.paths[key] = h
        require(not expected or expected == h, "evidence digest differs " + key)
        return h

    def stage_row(self, row):
        for kind in ("task", "result"):
            self.add(row[kind + "_path"], row[kind + "_sha256"])
        for v in row.values():
            if isinstance(v, dict) and v.get("path") and v.get("sha256"):
                self.add(v["path"], v["sha256"])


def crash_plan(control, task, plan, rec, evidence):
    folder = control / "attempts" / rec["attempt"]
    for file, h in rec["artifacts"].items():
        evidence.add(folder / file, h)
    p = folder / "runtime-plan.json"
    evidence.add(p, rec["runtime_plan_sha256"])
    old, past = migration.read_plan(p, rec["runtime_plan_sha256"], task, rec["fingerprint"])
    first = read(folder / "runtime-first-update.json")
    restored = past[-1]["checkpoint"]
    require(
        first["status"] == "passed"
        and first["fingerprint"] == rec["fingerprint"]
        and first["restored"]["checkpoint_sha256"] == restored["sha256"]
        and first["runtime_plan_sha256"] == sha(p)
        and first["restored"]["state_sha256"] == restored["state_sha256"],
        "SIGBUS predecessor differs",
    )
    checkpoint = read(folder / "checkpoint.json")["current"]
    require(
        all(checkpoint[k] == rec["checkpoints"]["current"][k] for k in checkpoint), "SIGBUS checkpoint differs"
    )
    observed = [json.loads(x) for x in (folder / "validation.jsonl").read_text().splitlines()]
    tokens = sum(x["tokens"] for x in observed)
    prior = old["evaluation"]["prior_observed_tokens"]
    runtime = dict(
        schema="tide-runtime-attempt/v1",
        declared=old["source_runtime"],
        observed=first["runtime"],
        run=rec["job"],
        allocation=first["allocation"],
        runtime_plan_sha256=sha(p),
        prior_result_hashes=[v["sha256"] for v in old["prior_results"]],
    )
    event = migration.checkpoint_observation(
        task,
        rec["fingerprint"],
        checkpoint,
        runtime,
        parent=restored,
        initial=migration.inherited_evaluation(old, task),
        cause={},
        origin="sealed_crash",
        evaluation=dict(
            tokens=tokens, prior_attempt_tokens=prior, cumulative_task_observed_tokens=tokens + prior
        ),
    )
    event["crash_receipt_sha256"] = (
        sha(control / "consolidation/failed-attempts" / (rec["attempt"] + ".json"))
        if (control / "consolidation/failed-attempts" / (rec["attempt"] + ".json")).is_file()
        else digest(rec)
    )
    body = raw(event)
    plan["prior_results"] = [
        *old["prior_results"],
        dict(
            path="sealed-crash/" + rec["attempt"], sha256=hashlib.sha256(body).hexdigest(), json=body.decode()
        ),
    ]
    history = migration.history_for(plan, task, rec["fingerprint"])
    plan["evaluation"] = migration.evaluation_plan(task, history, plan["reserved_evaluation_tokens"])
    return dict(sha256=checkpoint["sha256"], size=checkpoint["size_bytes"], steps=checkpoint["steps"])


def build(args, release):
    from tide_calibration import prepare
    from tide_cloud_dispatch import descriptor

    out = args.output.resolve()
    release.mkdir(parents=True, exist_ok=True)
    control, area = args.control.resolve(), args.calibration.resolve()
    root = control / "campaign/campaign"
    payload = control / "payload"
    production = read(payload / "production.json")
    state = read(control / "state.json")
    require(sha(payload / "production.json") == state["production_sha256"], "production differs")
    evidence = Evidence(release)
    for name, h in production["files"].items():
        require(sha(payload / name) == h, "payload differs " + name)
    shutil.copytree(payload / "bases", release / "payload/bases", dirs_exist_ok=True)
    objects = Objects(out / "objects/sha256", args.cache)
    paused = retained(control, area, objects)
    report = read(root / "stage-a-report.json")
    manifest = read(root / "model-manifest.json")
    require(report["status"] == "passed", "Stage A gate is closed")
    for row in report["evidence"]:
        evidence.stage_row(row)
    for name in (
        "model-manifest",
        "stage-a-report",
        "control-catalog",
        "control-matching",
        "selected",
        "model-resources",
    ):
        source = root / (name + ".json")
        target = release / "campaign/campaign" / source.name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
    for name in ("production.json",):
        shutil.copyfile(payload / name, release / "payload" / name)
    models = {r["id"] for r in manifest["models"]}
    matches = read(root / "control-catalog.json")["matches"]
    uses = Counter(v["control_id"] for v in matches)
    require(len(models) == 466 and len(matches) == 1032, "wrong final cohort")
    with tempfile.TemporaryDirectory() as temp:
        staging = Path(temp)
        for name in ("models.json", "config.json"):
            shutil.copyfile(area / name, staging / name)
        shutil.copytree(area / "specs", staging / "specs")
        frozen = {n: (area / "workers" / FROZEN_WORKER / n).read_text() for n in FILES}
        require(
            digest({n: hashlib.sha256(v.encode()).hexdigest() for n, v in frozen.items()}) == FROZEN_WORKER,
            "unbound model exporter",
        )
        index = prepare(staging, control, files=frozen)
        require(
            not read(staging / "inventory-review.json") and models <= index.keys(),
            "incomplete final calibration inventory",
        )
        rows = {m: index[m] for m in sorted(models)}
        require(all(r["formal"] for r in rows.values()), "model without final admission")
        old = read(area / "dispatch.json")
        bindings = {r[k] for r in rows.values() for k in ("binding", "development_binding") if r.get(k)}
        bindings.update(old["endpoints"])
        bindings.update(k.split("/")[0] for k in paused)
        for b in sorted(bindings):
            source = staging / "specs" / (b + ".json")
            require(sha(source) == b, "spec differs")
            spec = read(source)
            require(spec["model"] in rows, "unowned evidence")
            dest = release / "specs" / source.name
            dest.parent.mkdir(exist_ok=True)
            shutil.copyfile(source, dest)
            for p in spec["parents"].values():
                objects.add(p["sha256"], p["size"], "calibration_parent")
            for name, h in spec["bundle"].items():
                worker = area / "workers" / digest(spec["bundle"]) / name
                evidence.add(worker, h)
    native = {}
    finished = {}
    reservations = state["budget"]["b_evaluation"]
    inventory = read(control / "work-inventory.json")["rows"]
    crash = {
        read(p)["fingerprint"]: read(p) for p in (control / "consolidation/failed-attempts").glob("*.json")
    }
    for p in (control / "consolidation/failed-attempts").glob("*.json"):
        evidence.add(p)
    for mid in sorted(models):
        directory = root / "model-admissions" / mid
        for p in directory.glob("*.json"):
            evidence.add(p)
        gate = read(directory / "formal.json")
        (taskid,) = gate["allowed_task_ids"]
        fp = gate["task_sha256"][taskid]
        taskfile = root / "tasks" / taskid / "task.json"
        evidence.add(taskfile, fp)
        for k in ("report", "manifest"):
            evidence.add(gate[k + "_path"], gate[k + "_sha256"])
        t = read(taskfile)
        require(
            t["model_id"] == mid and t["seed"] == 2026112011 and t["target_tokens"] == FORMAL,
            "wrong original B",
        )
        old = state["accepted"].get(fp)
        if old:
            require(old["runq_status"] == "completed", "nonterminal original B")
            result = read(old["result_path"])
            for k in ("task_path", "result_path", "verdict_path", "receipt_path", "runtime_plan_path"):
                if old.get(k):
                    evidence.add(old[k])
            require(
                result["task_sha256"] == fp
                and result["status"] == "completed"
                and result["training"]["tokens"] == FORMAL
                and result["validation_final"]["tokens"] == 16384
                and sha(old["result_path"]) == read(old["receipt_path"])["artifacts"]["result.json"]["sha256"],
                "invalid old B",
            )
            finished[mid] = dict(
                fingerprint=fp,
                result=sha(old["result_path"]),
                checkpoint=result["checkpoint"]["sha256"],
                nll=result["validation_final"]["nll"],
                batch=t["batch_size"],
                backend=t["device"],
            )
            continue
        r = dict(inventory.get(fp, {}))
        r.update(state["retries"].get(fp, {}))
        backend = t["device"].split(":")[0]
        hbm = read(directory / "hbm.json")["reservations"].get(taskid) or {}
        r.update(
            id=taskid,
            path=str(taskfile),
            fingerprint=fp,
            backend=backend,
            phase="b",
            threads=r.get("threads") or t["cpu_threads"],
            ram_mib=max(r.get("ram_mib") or 0, math.ceil(t.get("reserved_rss_bytes", 0) / MI)),
            hbm_mib=max(r.get("hbm_mib") or 0, math.ceil(hbm.get("reservation_bytes", 0) / MI)),
        )
        ram_basis = "frozen_request"
        if not r["ram_mib"]:
            samples = [read(v["result_path"]) for v in read(gate["report_path"])["evidence"]]
            same = [v for v in samples if v["device"].split(":")[0] == backend]
            peak = max(v.get("device_memory", {}).get("cpu_rss_peak_bytes", 0) for v in (same or samples))
            require(peak > 0, "missing measured RAM for " + mid)
            r["ram_mib"] = math.ceil(1.25 * peak / MI)
            ram_basis = "stage_a_rss_peak_times_1.25"
        reserved = reservations.get(taskid, {}).get("reserved_tokens", 0)
        r["reserved_evaluation_tokens"] = reserved
        d, _ = descriptor(control, r, "efs", "initial", production)
        plan = migration.build_runtime_plan(
            taskfile, prior_results=r.get("prior_results", ()), reserved_evaluation_tokens=reserved, efs=True
        )
        if fp in crash:
            d["resume"] = crash_plan(control, t, plan, crash[fp], evidence)
        for oldpath, item in d["references"].items():
            if "bytes" not in item:
                objects.add(item["sha256"], item["size"], "native_reference", oldpath)
        native[mid] = {
            k: d[k] for k in ("task", "fingerprint", "backend", "threads", "ram_mib", "hbm_mib", "resume")
        }
        require(r["ram_mib"] > 0 and (backend == "cpu" or r["hbm_mib"] > 0), "missing booking " + taskid)
        native[mid]["ram_basis"] = ram_basis
        native[mid]["evaluation_limit"] = evaluation_bound(t)
        desc = {
            k: d[k]
            for k in ("task", "fingerprint", "original_path", "source", "task_bytes", "references", "resume")
        }
        put(release / "native" / (fp + ".json"), dict(descriptor=desc, plan=plan))
    endpoints = {}
    for folder in (area / "published").iterdir():
        for p in sorted(folder.glob("*.json")):
            item = read(p)
            r = read(area / "rank-records" / folder.name / p.name)
            require(
                r["binding"] == item["binding"] == folder.name
                and r["plan"] == item["plan"]
                and [v["sha256"] for v in json.loads(r["records"]["resume.json"])["ranks"]] == item["hashes"],
                "archive rank set differs",
            )
            endpoints.setdefault(folder.name, {})[p.stem] = dict(
                endpoint=item["endpoint"], records={n: json.loads(v) for n, v in r["records"].items()}
            )
    require(
        sum(map(len, endpoints.values())) == 137 and len(finished) == 186 and len(native) == 280,
        "offline inventory differs",
    )
    put(
        release / "study.json",
        dict(
            models=rows,
            native=native,
            completed=finished,
            priority=uses,
            paused=paused,
            endpoints=endpoints,
            budget=state["budget"],
            deadline=production["deadline_unix"],
        ),
    )
    put(release / "audit/paths.json", evidence.paths)
    for path in (control / "consolidation/paused-ranks").glob("*.json"):
        shutil.copyfile(path, release / "audit" / path.name)
    files = (
        "tide_batch.py",
        "tide_cloud_node.py",
        "tide_portable.py",
        "tide_segmented_worker.py",
        "tide_calibration_node.py",
        "tide_calibration_products.py",
        "benchmark_tide_data_parallel.py",
        "tide_calibration_rules.py",
        "tide_calibration_plan.py",
    )
    target = release / "worker"
    target.mkdir(exist_ok=True)
    for name in files:
        shutil.copyfile(TOOLS / name, target / name)
    shutil.copyfile(REPO / "pilotlab/runtime_migration3.py", target / "runtime_migration3.py")
    receipt = REPO / "docs/evidence/r3-efs-local-qualification-20261201.json"
    (release / "evidence").mkdir(exist_ok=True)
    shutil.copyfile(receipt, release / "evidence" / receipt.name)
    package = next(args.runq.glob("runq-*.tar.gz"))
    ref = read(args.runq / "release.json")
    require(
        sha(package) == production["runq_sha256"] == ref["sha256"]
        and ref["commit"] == production["runq_commit"],
        "wrong runq release",
    )
    with tarfile.open(package) as archive:
        archive.extractall(release / "tools", filter="data")
    for row in objects.catalog.values():
        row["roles"].sort()
    put(release / "objects.json", objects.catalog)
    report = dict(
        models=len(models),
        native_done=len(finished),
        native_remaining=len(native),
        native_resume=sum(bool(x["resume"]) for x in native.values()),
        segment_endpoints=sum(map(len, endpoints.values())),
        paused=len(paused),
        object_count=len(objects.catalog),
        object_bytes=sum(v["size"] for v in objects.catalog.values()),
        evidence=len(evidence.paths),
    )
    if not args.plan:
        objects.fetch(args.workers)
    return seal(args, release, state["production_sha256"], ref, report)


def make_policy(args, study, production):
    forecast = args.control / "completion-plan.json"
    plan = read(forecast)
    require(plan["production_sha256"] == production, "duration forecast belongs to another campaign")
    rows = {r["model"]: r for r in plan["tasks"] if r["phase"] == "b"}
    require(rows.keys() == study["models"].keys(), "duration forecast has a different model population")
    models = {}
    for mid, row in rows.items():
        rate = row["tokens_per_second"]
        require(rate and math.isfinite(rate) and rate > 0 and row["target_tokens"] == FORMAL
                and row["seed"] == 2026112011, "invalid baseline forecast for " + mid)
        item = {"full_hours": FORMAL / rate / 3600}
        if mid in study["native"]:
            native = study["native"][mid]
            remaining = row["hours"]
            require(math.isfinite(remaining) and remaining >= 0
                    and row.get("fingerprint") in (None, native["fingerprint"]), "wrong native forecast " + mid)
            item.update(remaining_hours=remaining, native_role="filler" if native["backend"] == "npu"
                        and remaining <= 12 else "excluded_cpu" if native["backend"] == "cpu" else "excluded_long")
        models[mid] = item
    policy = dict(schema="tide-r3-efs-policy/v2", max_filler_hours=12, forecast_sha256=sha(forecast), models=models)
    return policy


def seal(args, release, production, runq, report):
    from r3_efs.planning import reference_rates
    study = read(release / "study.json")
    # Specs and checkpoint plan digests retain the original date as source evidence.
    # This release has a finite task graph and no campaign wall-clock deadline.
    study["source_deadline_unix"] = study["deadline"]
    study["deadline"] = None
    put(release / "study.json", study)
    if not (args.from_v2 or args.from_v3):
        put(release / "policy.json", make_policy(args, study, production))
    policy = read(release / "policy.json")
    counts = Counter(v["native_role"] for v in policy["models"].values() if "native_role" in v)
    report = {**report, "native_scope": dict(counts)}
    print(json.dumps(report), flush=True)
    if args.plan:
        return
    shutil.copyfile(TOOLS / "tide_efs.py", release / "job.py")
    shutil.copyfile(TOOLS / "tide_efs_results.py", release / "results.py")
    shutil.copyfile(TOOLS / "tide_efs_checkpoints.py", release / "checkpoints.py")
    for name in ("tide_segmented_worker.py", "tide_calibration_products.py"):
        shutil.copyfile(TOOLS / name, release / "worker" / name)
    put(release / "planning-rates.json", reference_rates(release, study))
    shutil.copytree(TOOLS / "r3_efs", release / "r3_efs", dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns("__pycache__", "export.py", "*.pyc"))
    guide = (REPO / "docs/r3-efs.md").read_text()
    (release / "README.md").write_text(
        guide.replace("../scripts/tide_calibration_rules.py", "worker/tide_calibration_rules.py")
        .replace("r3-efs-checkpoints.md", "CHECKPOINTS.md")
    )
    guide = (REPO / "docs/r3-efs-checkpoints.md").read_text()
    base = study["models"][sorted(study["models"])[0]]["source"]
    (release / "CHECKPOINTS.md").write_text(guide.replace("../scripts/tide_efs_checkpoints.py", "checkpoints.py")
        .replace("../pilotlab/worker3.py", f"payload/bases/{base}/source/pilotlab/worker3.py")
        .replace("../scripts/tide_segmented_worker.py", "worker/tide_segmented_worker.py")
        .replace("../scripts/r3_efs/execution.py", "r3_efs/execution.py"))
    # This copy can travel by itself. Show optional source references as paths in the release.
    manual = (release / "README.md").read_text().replace("(CHECKPOINTS.md)", "(#checkpoint-guide)")
    manual += '\n<a id="checkpoint-guide"></a>\n\n' + (release / "CHECKPOINTS.md").read_text()
    (release / "FIELD-GUIDE.md").write_text(re.sub(r"\[([^\]]+)\]\((?!#)([^)]+)\)",
                                                  r"\1（发布目录内的 `\2`）", manual))
    manifest = {
        str(p.relative_to(release)): dict(size=p.stat().st_size, sha256=sha(p))
        for p in sorted(release.rglob("*"))
        if p.is_file() and p != release / "release.json"
    }
    put(
        release / "release.json",
        dict(
            schema="tide-r3-efs/v4",
            production=production,
            image=IMAGE_NAME + ":r1",
            image_digest=IMAGE_DIGEST,
            files=manifest,
            runq=runq,
            summary=report,
        ),
    )
    return dict(
        schema="tide-r3-efs-run/v4",
        release=sha(release / "release.json"),
        production=production,
        deadline=study["deadline"],
    )


def upgrade(args, release):
    source, expected = next((p, h) for p, h in ((args.from_v3, V3), (args.from_v2, V2), (args.from_v1, V1)) if p)
    base = source.resolve(strict=True)
    require(sha(base / "release.json") == expected, "unexpected base release digest")
    catalog = read(base / "release.json")
    for name, info in catalog["files"].items():
        source = base / name
        dest = release / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, dest)
        require(sha(dest) == info["sha256"], "changed base input " + name)
    return seal(args, release, catalog["production"], catalog["runq"], catalog["summary"])


def export(args):
    from r3_efs.ledger import bind

    out = args.output.resolve()
    builder = upgrade if args.from_v1 or args.from_v2 or args.from_v3 else build
    if args.plan:
        with tempfile.TemporaryDirectory(prefix="tide-inventory-") as work:
            builder(args, Path(work) / VERSION)
        return
    releases = out / "releases"
    releases.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=releases, prefix=".building-") as workspace:
        staged = Path(workspace) / VERSION
        manifest = builder(args, staged)
        dest = releases / VERSION
        try:
            os.rename(staged, dest)
        except OSError:
            if not (dest / "release.json").is_file() or sha(dest / "release.json") != manifest["release"]:
                raise
        bind(out / "runs/r3-ab-v4/manifest.json", manifest)
        print("sealed", manifest["release"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--control", type=Path, default=REPO / ".local/modelarts-r3/control")
    p.add_argument("--calibration", type=Path, default=REPO / ".local/r3-calibration-20261130")
    p.add_argument(
        "--cache", type=Path, default=Path("/mi/sfs_turbo/zlong/tide-learning-lab-cloud/r3-20261128/objects")
    )
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--runq", type=Path)
    source.add_argument("--from-v1", type=Path, help="复用 v1 已封存的发布目录，仅生成新版发布和运行清单")
    source.add_argument("--from-v2", type=Path, help="复用 v2 已封存的科学输入和派发范围")
    source.add_argument("--from-v3", type=Path, help="复用 v3 的冻结研究输入，导出无全批日期截止的发布")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--plan", action="store_true", help="build inventory without fetching object bodies")
    export(p.parse_args())
