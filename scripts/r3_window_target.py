"""Freeze a standalone, target-only R3 release and package its exact content-addressed inputs."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
from statistics import median
import sys
import tarfile
import tempfile

from r3_efs.assets import put, read, sha
from r3_efs.export import inventory
from r3_efs.ledger import bind, Ledger
from r3_efs.policy import NPU, Policy
from r3_efs.study import Study
from tide_calibration_plan import MI, SCREEN, FOLLOW
from tide_efs_results import fingerprint

HERE = Path(__file__).resolve().parent
V5 = "81b104e1b651d7900c06124b8ad16c987a9239838b2a44d5b376eb36bf02d37f"
RELEASE = Path("releases/r3-efs-v6")
RUN = Path("runs/r3-ab-v6")
OBJECTS = Path("objects/sha256")
PRIORITIES = [
    "multiscale_timed-d256-x_reverse-mixed9-e7d7132220",
    "multiscale_timed-d256-k-mixed9-fa94f99487",
    "low-activity-multiscale_timed-mixed-n16-d128-k8-c75f97de35",
]
ANCHOR = FOLLOW - MI // 8


def require(value, reason):
    if not value:
        raise ValueError(reason)


def target_plan(data, old_policy):
    owners = dict.fromkeys(data["models"], NPU)
    require(len(owners) == 466 and all(m in owners for m in PRIORITIES), "unexpected target cohort")
    # Previously measured rates do not provide a screening endpoint on this site.
    data["endpoints"] = {
        b: {n: p for n, p in g.items() if p["endpoint"]["case"].endswith("-prefix")}
        for b, g in data["endpoints"].items()
    }
    data["endpoints"] = {b: g for b, g in data["endpoints"].items() if g}
    data["paused"] = {n: p for n, p in data["paused"].items() if n.endswith("-prefix")}
    data["warm_starts"] = {}
    data["initial_strategy"] = dict(mode="finish", fillers=False, prefer_models=PRIORITIES)
    for value in old_policy["models"].values():
        if "native_role" in value and value["native_role"] != "imported":
            value["native_role"] = "excluded_original"
    return owners


def source_child(base, name):
    p = (base / name).resolve(strict=True)
    require(
        not Path(name).is_absolute() and p.is_relative_to(base.resolve()), "evidence path escapes its root"
    )
    return p


def relative_logs(name, generation, ranks):
    base = Path("attempts") / name / f"g{generation}"
    return [{**r, "log": str(base / f"rank-{r['rank']}.log")} if "log" in r else r for r in ranks]


def failure_history(run, job, accepted):
    from r3_window_run import folder, rank_failure

    history = []
    final = accepted.get("generation", 0)
    if accepted.get("state") not in ("failed", "retry"):
        final -= 1
    for generation in range(1, final + 1):
        area = folder(run, job["id"], generation)
        if (area / "failure.json").is_file():
            failure = read(area / "failure.json")
        elif (area / "stop.json").is_file() and (area / "attempt.json").is_file():
            stop = read(area / "stop.json")
            if stop["reason"] not in ("rank failure", "out of memory", "HCCL IPC notification failed"):
                continue
            attempt = read(area / "attempt.json")
            paths = [area / f"runq-{i}.json" for i in range(len(attempt["devices"]))]
            details = rank_failure(run, job, attempt, [read(p) if p.is_file() else None for p in paths])
            why = stop["reason"]
            if any("hccl_ipc_evidence" in v for v in details):
                why = "HCCL IPC notification failed"
            failure = dict(reason=why, ranks=details, at=stop["at"])
        else:
            continue
        history.append({**failure, "generation": generation, "ranks": relative_logs(job["id"], generation, failure["ranks"])})
    return history


def stage_evidence(stage, source, data, catalog, run, manifest_path):
    bodies, outcomes, observations = {}, [], []
    if run is None:
        return (
            bodies,
            dict(schema="tide-r3-window-transfer/v1", source_release=V5, tasks=outcomes),
            observations,
        )
    from r3_window_run import timing_placement
    from r3_window_worker import validate_result

    manifest_path = manifest_path or run / "window.json"
    manifest = read(manifest_path)
    if (run / "window.json").is_file():
        require(sha(run / "window.json") == sha(manifest_path), "controller and requested local plan differ")
    controls = read(run / "controller.json") if (run / "controller.json").is_file() else {}
    controller = controls.get("tasks", {})
    jobs = sorted(manifest["tasks"], key=lambda j: j["id"])
    require(len(jobs) == len({j["id"] for j in jobs}), "duplicate local window task ID")
    cfg = read(run / "window-state.json") if (run / "window-state.json").is_file() else None
    if cfg:
        from r3_window_run import admission_reason, enabled, failed_dependencies

        blocked = failed_dependencies({j["id"]: j for j in jobs}, controller)
    for job in jobs:
        name = job["id"]
        require(
            isinstance(name, str) and Path(name).name == name and name not in (".", ".."), "invalid window ID"
        )
        row = dict(
            task=name,
            mode=job["mode"],
            model=job["model"],
            case=job["case"],
            batch=job["batch"],
            ranks=job["ranks"],
        )
        outcomes.append(row)
        result_file = run / "jobs" / name / "result.json"
        accepted = controller.get(name, {})
        row["controller_state"] = accepted.get("state", "unstarted")
        if cfg:
            row["selected"] = enabled(cfg, job)
        try:
            history = failure_history(run, job, accepted)
        except (OSError, ValueError, KeyError, TypeError) as error:
            row["failure_history_error"] = str(error)
        else:
            if history:
                row["failed_attempts"] = history
        for field in ("generation", "reason"):
            if field in accepted:
                row[field] = accepted[field]
        if "rank_failures" in accepted:
            row["rank_failures"] = relative_logs(name, accepted["generation"], accepted["rank_failures"])
        if "devices" in accepted:
            row["physical_chips"] = accepted["devices"]
        if row["controller_state"] != "accepted":
            row["status"] = "failed" if row["controller_state"] == "failed" else "unfinished"
            if cfg and row["controller_state"] in ("unstarted", "pending", "retry"):
                row["admission"] = (
                    admission_reason(job, controller, blocked, controls.get("inventory"))
                    if row["selected"]
                    else {"reason": "optional work order disabled"}
                )
            continue
        if not result_file.is_file():
            row.update(status="fallback", reason="accepted generation has no result.json")
            continue
        try:
            value = validate_result(run, job, source, check_bodies=job["mode"] in ("prefix", "anchor"))
            receipt = result_file.read_bytes()
            digest = hashlib.sha256(receipt).hexdigest()
            require(
                accepted["result_sha256"] == digest
                and accepted["generation"] == value["run_generation"]
                and json.loads(receipt) == value,
                "controller and window worker disagree on the accepted generation",
            )
            b, case, mode = value["binding"], value["case"], value["mode"]
            mid = value["model"]
            expected = data["models"][mid].get("development_binding", data["models"][mid]["binding"])
            require(
                mode == job["mode"]
                and value["release"] == V5
                and expected == b
                and case.startswith(("s0-", "s1-")),
                "only frozen development tasks are eligible",
            )
            spec = read(source / "specs" / (b + ".json"))
            c = spec["cases"][case]
            require(
                c["batch"] == value["batch"] and c["ranks"] == value["ranks"],
                "window shape differs from release",
            )
            measurements = value["measurements"]
            require(
                measurements["site"] == "local-window-npu"
                and measurements["runtime"] == spec["cloud_runtime"],
                "runtime or site differs from the agreed local target-image window",
            )
            elapsed = measurements["train_seconds"]
            rate = measurements["train_tps"]
            require(
                rate > 0 and elapsed > 0 and math.isfinite(rate) and math.isfinite(elapsed),
                "missing observed training speed",
            )
            parts = value["checkpoints"]
            entry = None
            if mode in ("prefix", "anchor"):
                rec = value["records"]["resume.json"]
                require(
                    rec["plan"] == value["plan"]
                    and rec["case"] == case
                    and rec["tokens"] == value["tokens"]
                    and len(parts) == len(rec["ranks"]) == c["ranks"]
                    and len({p["generation"] for p in rec["ranks"]}) == 1,
                    "rank generation, model plan or exposure differs",
                )
                for i, (p, r) in enumerate(zip(parts, rec["ranks"])):
                    require(
                        p["rank"] == i
                        and p["sha256"] == r["sha256"]
                        and r["task_id"] == c["task"]
                        and r["tokens"] == rec["tokens"]
                        and r["coverage"] == rec["coverage"],
                        "rank set differs",
                    )
                if mode == "prefix":
                    require(
                        case in ("s0-prefix", "s1-prefix") and rec["tokens"] == MI and c["kind"] == "prefix",
                        "expected a complete 1 Mi development prefix",
                    )
                    p = dict(endpoint=value["endpoint"], records=value["records"])
                    n = f"{case}@{MI}"
                    existing = data["endpoints"].get(b, {}).get(n)
                    require(
                        not existing or existing["endpoint"]["checkpoints"] == p["endpoint"]["checkpoints"],
                        "a frozen prefix already exists; preserve the original",
                    )
                    entry = p
                else:
                    pre = value["screen_ancestry"]
                    require(
                        c["kind"] == "development"
                        and rec["tokens"] == ANCHOR
                        and pre["plan"] == rec["plan"]
                        and pre["case"] == case
                        and pre["tokens"] == SCREEN
                        and fingerprint(pre["coverage"])
                        and len(pre["states"]) == c["ranks"]
                        and all(map(fingerprint, pre["states"])),
                        "anchor has no complete same-arm screen ancestry",
                    )
                    n = b + "/" + case
                    require(n not in data["warm_starts"], "an anchor for the same arm is already registered")
                    entry = dict(screen_ancestry=pre, resume=rec, result_sha256=digest)
                new = {p["sha256"]: source_child(run, p["path"]) for p in parts}
                require(
                    all(new[p["sha256"]].stat().st_size == p["size"] for p in parts),
                    "checkpoint size differs",
                )
                require(
                    all(
                        p["sha256"] not in catalog or catalog[p["sha256"]]["size"] == p["size"] for p in parts
                    ),
                    "conflicting content address",
                )
            usage = measurements["rank_usage"]
            require(
                len(usage) == c["ranks"]
                and [p["rank"] for p in usage] == list(range(c["ranks"]))
                and all(
                    math.isfinite(measurements[k]) and measurements[k] >= 0
                    for k in ("peak_ram_mib_per_rank", "peak_hbm_mib_per_rank")
                ),
                "incomplete per-rank resource measurement",
            )
            require(
                [r["chip"] for r in usage] == accepted["devices"],
                "controller placement differs from checkpoint group",
            )
            threads = job["threads_per_rank"]
            require(type(threads) is int and threads > 0, "invalid thread width")
            sampling = timing_placement(run, job, accepted)
            location = Path("window/results") / (digest + ".json")
            dest = stage / location
            dest.parent.mkdir(parents=True, exist_ok=True)
            try:
                dest.write_bytes(receipt)
            except OSError:
                dest.unlink(missing_ok=True)
                raise
            if entry:
                if mode == "prefix":
                    data["endpoints"].setdefault(b, {})[n] = entry
                else:
                    data["warm_starts"][n] = entry
                for p in parts:
                    h = p["sha256"]
                    bodies[h] = new[h]
                    catalog.setdefault(h, dict(size=p["size"], roles=["local_" + mode]))
            row.update(
                status="admitted" if entry else "engineering_only",
                source_result=str(location),
                sha256=digest,
                accepted_generation=accepted["generation"],
            )
            observations.append(
                dict(
                    task=name,
                    model=mid,
                    case=case,
                    batch=c["batch"],
                    ranks=c["ranks"],
                    threads=threads,
                    mode=mode,
                    result_sha256=digest,
                    measurement=measurements,
                    binding=b,
                    placement=sampling,
                )
            )
        except (OSError, ValueError, TypeError, KeyError, IndexError, RuntimeError) as error:
            row.update(status="fallback", reason=str(error))
    return (
        bodies,
        dict(
            schema="tide-r3-window-transfer/v1",
            source_release=V5,
            window_sha256=sha(manifest_path),
            tasks=outcomes,
        ),
        observations,
    )


def driver_hbm_mib(placement):
    generations = [placement, *placement.get("earlier_generations", {}).values()]
    return max((rank.get("peak_hbm_bytes", 0) / 2**20
                for sample in generations for rank in sample.get("ranks", {}).values()), default=0)


def profiles(observations):
    grouped = defaultdict(list)
    for entry in observations:
        group = "prefix" if entry["mode"] == "prefix" else "arm"
        k = f"{entry['model']}/{entry['batch']}/{entry['ranks']}/{entry['threads']}/{group}"
        grouped[k].append(entry)
    table = {}
    for k, entries in grouped.items():
        rows = [e["measurement"] for e in entries]
        timed = [e for e in entries if e["placement"]["status"] == "sampled_exclusive"]
        driver_hbm = max(driver_hbm_mib(e["placement"]) for e in entries)
        table[k] = dict(
            train_tps=median(e["measurement"]["train_tps"] for e in timed) if timed else None,
            rate_results=sorted(e["result_sha256"] for e in timed),
            hbm_mib=math.ceil(max(driver_hbm, max(r["peak_hbm_mib_per_rank"] for r in rows))),
            ram_mib=math.ceil(max(r["peak_ram_mib_per_rank"] for r in rows)),
            results=sorted(e["result_sha256"] for e in entries),
            source_bindings=sorted({e["binding"] for e in entries if "binding" in e}),
        )
    return dict(
        schema="tide-r3-window-measurements/v1",
        source="local-window-npu",
        profiles=table,
        observations=observations,
    )


def reservation_floors(plan, source, data):
    """The local window's resource requests also apply to other seeds with the same model and shape."""
    require(
        plan["schema"] == "tide-r3-local-window/v1"
        and plan["source_release"] == V5
        and plan["production"] == read(source / "release.json")["production"],
        "window and frozen release differ",
    )
    specs = {}
    floors = {}
    for job in plan["tasks"]:
        mid, b, name = job["model"], job["binding"], job["case"]
        row = data["models"][mid]
        require(
            b == row.get("development_binding", row["binding"]) and name.startswith(("s0-", "s1-")),
            "foreign window arm",
        )
        if b not in specs:
            specs[b] = read(source / "specs" / (b + ".json"))
        case = specs[b]["cases"][name]
        require(
            case["batch"] == job["batch"]
            and case["ranks"] == job["ranks"]
            and specs[b]["tasks"][case["task"]]["seed"] == job["seed"],
            "window arm identity differs",
        )
        key_ = f"{mid}/{job['batch']}/{job['ranks']}"
        floor = floors.setdefault(key_, {"hbm_mib": 0, "ram_mib": 0})
        for field in floor:
            val = job[field + "_per_rank"]
            require(type(val) is int and val > 0, "window resource request must be a positive integer")
            floor[field] = max(floor[field], val)
    return floors


def selected_files(stage, data, catalog, owners):
    # Use the same input walk as the field entry point. The temporary catalog is overwritten before publication.
    put(stage / "objects.json", catalog)
    study = Study(
        stage,
        stage.parent / "dry-state",
        stage.parent / "dry-results",
        Ledger(stage.parent / "dry-state", "export"),
    )
    policy = Policy(stage, study.directory)
    return policy.inputs(study, owners, NPU)


def present_object(h, size, dirs, prepared):
    for p in (prepared.get(h), *(d / h for d in dirs)):
        if p is not None and p.is_file():
            require(p.stat().st_size == size and sha(p) == h, "incorrect input object " + str(p))
            return p
    raise FileNotFoundError("missing selected target input " + h)


def link_object(src, dst, h):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        if not os.path.samefile(src, dst):
            require(sha(dst) == h, "different installed object " + h)
        return
    try:
        os.link(src, dst)
    except FileExistsError:
        require(sha(dst) == h, "different concurrently installed object " + h)
    except OSError:
        with tempfile.NamedTemporaryFile(dir=dst.parent, delete=False) as out:
            tmp = Path(out.name)
        try:
            shutil.copyfile(src, tmp)
            require(sha(tmp) == h, "copied object digest differs")
            try:
                os.link(tmp, dst)
            except FileExistsError:
                require(sha(dst) == h, "different concurrently installed object " + h)
        finally:
            tmp.unlink(missing_ok=True)


class DigestingStream:
    def __init__(self, stream):
        self.stream, self.digest = stream, hashlib.sha256()

    def read(self, n):
        block = self.stream.read(n)
        self.digest.update(block)
        return block

    def write(self, block):
        self.digest.update(block)
        return self.stream.write(block)

    def tell(self):
        return self.stream.tell()


def archive_members(root):
    rel = root / RELEASE
    release = read(rel / "release.json")
    identity = sha(rel / "release.json")
    manifest = root / RUN / "manifest.json"
    require(read(manifest)["release"] == identity, "run and selected release identities differ")
    entries = {RELEASE / k: v for k, v in release["files"].items()}
    entries[RELEASE / "release.json"] = dict(sha256=identity, size=(rel / "release.json").stat().st_size)
    entries[RUN / "manifest.json"] = dict(sha256=sha(manifest), size=manifest.stat().st_size)
    entries.update(
        {OBJECTS / k: dict(sha256=k, size=v["size"]) for k, v in read(rel / "objects.json").items()}
    )
    entries[Path("TARGET-GUIDE.md")] = release["files"]["FIELD-GUIDE.md"]
    entries[Path("TARGET-INPUTS.sha256")] = release["files"]["input-checksums.sha256"]
    aliases = {
        "TARGET-GUIDE.md": rel / "FIELD-GUIDE.md",
        "TARGET-INPUTS.sha256": rel / "input-checksums.sha256",
    }
    members = []
    for name, rec in sorted(entries.items()):
        src = aliases.get(str(name), root / name)
        header = tarfile.TarInfo(name.as_posix())
        header.size = rec["size"]
        header.mode = 0o700 if name.parts[:2] != OBJECTS.parts and src.stat().st_mode & 0o100 else 0o600
        members.append((header, src, rec["sha256"]))
    return members


def verify_archive(path, members):
    """Verify the exact GNU headers, payloads, zero padding and EOF, even if the run lost its checksum."""
    with path.open("rb") as f:
        archive = DigestingStream(f)
        for head, _, h in members:
            header = head.tobuf(format=tarfile.GNU_FORMAT)
            require(archive.read(len(header)) == header, "different or damaged archive at " + head.name)
            body = hashlib.sha256()
            remaining = head.size
            while remaining:
                block = archive.read(min(remaining, 2**20))
                require(block, "truncated archive at " + head.name)
                body.update(block)
                remaining -= len(block)
            require(body.hexdigest() == h, "archive payload changed " + head.name)
            pad = bytes(-head.size % tarfile.BLOCKSIZE)
            require(archive.read(len(pad)) == pad, "damaged archive padding at " + head.name)
        end = 2 * tarfile.BLOCKSIZE
        tail = bytes(end + (-(f.tell() + end) % tarfile.RECORDSIZE))
        require(archive.read(len(tail)) == tail and not archive.read(1), "truncated or extended archive")
        return archive.digest.hexdigest()


def package(root, dest, *, members=None):
    """Publish a deterministic tar; a rerun verifies the previously published bytes."""
    require(dest.suffix == ".tar", "use a .tar destination for the target package")
    dest = dest.resolve()
    dest.parent.mkdir(parents=True, exist_ok=True)
    side = dest.with_name(dest.name + ".sha256")
    if members is None:
        members = archive_members(root)
    with tempfile.TemporaryDirectory(dir=dest.parent, prefix=".target-package-") as tmp:
        if dest.exists():
            digest = verify_archive(dest, members)
        else:
            require(not side.exists() or dest.exists(), "checksum already exists without its archive")
            path = Path(tmp) / "bundle.tar"
            with path.open("wb") as f:
                out = DigestingStream(f)
                with tarfile.open(mode="w", fileobj=out, format=tarfile.GNU_FORMAT, copybufsize=2**20) as tar:
                    for head, src, h in members:
                        require(src.stat().st_size == head.size, "input size changed " + head.name)
                        with src.open("rb") as raw:
                            body = DigestingStream(raw)
                            tar.addfile(head, body)
                            require(
                                body.digest.hexdigest() == h and not raw.read(1),
                                "input changed while archiving " + head.name,
                            )
                f.flush()
                os.fsync(f.fileno())
                digest = out.digest.hexdigest()
            try:
                os.link(path, dest)
            except FileExistsError:
                require(sha(dest) == digest, "different archive concurrently published to " + str(dest))

        checksum = Path(tmp) / "checksum"
        checksum.write_text(f"{digest}  {dest.name}\n", encoding="utf-8")
        try:
            os.link(checksum, side)
        except FileExistsError:
            require(side.read_bytes() == checksum.read_bytes(), "different existing archive checksum")
    return dict(archive=str(dest), sha256=digest, bytes=dest.stat().st_size)


def build(args):
    from r3_window_device_update import MODULE, PIN, adapter

    source = args.from_v5.expanduser().resolve(strict=True)
    require(sha(source / "release.json") == V5, "expected the validated v5 release " + V5)
    old = read(source / "release.json")
    root = args.output.expanduser().resolve()
    require(
        root not in (source, source.parent, source.parents[1]) and not root.is_relative_to(source),
        "use a separate writable target release root",
    )
    object_dirs = [d.resolve() for d in (args.object_dir or [])] + [
        root / OBJECTS,
        source.parents[1] / OBJECTS,
    ]
    releases = root / RELEASE.parent
    releases.mkdir(parents=True, exist_ok=True)
    overlays = {
        f"r3_efs/{name}.py": HERE / "r3_efs" / f"{name}.py"
        for name in ("study", "execution", "dispatch", "node", "policy", "planning", "simulation",
                     "ledger", "exchange", "capacity", "hbm", "assets", "sites", "confirmations", "target_placement")
    }
    overlays.update(
        {
            "job.py": HERE / "tide_efs.py",
            "checkpoints.py": HERE / "tide_efs_checkpoints.py",
            "results.py": HERE / "tide_efs_results.py",
            "worker/tide_segmented_worker.py": HERE / "tide_segmented_worker.py",
            "worker/tide_worker_profile.py": HERE / "tide_worker_profile.py",
            "worker/tide_calibration_rules.py": HERE / "tide_calibration_rules.py",
            "r3_window_recovery_proof.py": HERE / "r3_window_recovery_proof.py",
            "FIELD-GUIDE.md": HERE.parent / "docs/r3-target-window.md",
            "README.md": HERE.parent / "docs/r3-target-window.md",
        }
    )
    overlays[MODULE] = adapter(old)
    data = read(source / "study.json")
    old_policy = read(source / "policy.json")
    catalog = read(source / "objects.json")
    owners = target_plan(data, old_policy)
    with tempfile.TemporaryDirectory(dir=releases, prefix=".prepare-v6-") as tmp:
        stage = Path(tmp) / RELEASE.name
        stage.mkdir()
        for name, rec in old["files"].items():
            input_file = source / name
            require(
                input_file.stat().st_size == rec["size"] and sha(input_file) == rec["sha256"],
                "frozen v5 file changed " + name,
            )
            out = stage / name
            out.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(overlays.get(name, input_file), out)
        for name in overlays.keys() - old["files"].keys():
            path = stage / name
            path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(overlays[name], path)
        plan_file = args.window_plan or (args.evidence_dir / "window.json" if args.evidence_dir else None)
        floor = reservation_floors(read(plan_file), source, data) if plan_file else {}
        if plan_file:
            shutil.copyfile(plan_file, stage / "window-plan.json")
        source_bodies, report, observations = stage_evidence(
            stage, source, data, catalog, args.evidence_dir, plan_file
        )
        from r3_efs.capacity import local_capacity_watch
        watch = {(m, 64, 4): dict(model=m, batch=64, ranks=4) for m,row in data["models"].items()
                 if [64, 4] in row["candidates"]}
        if args.evidence_dir and plan_file:
            for entry in local_capacity_watch(args.evidence_dir, read(plan_file)):
                model, batch, ranks = entry["model"], entry["batch"], entry["ranks"]
                if [batch, ranks] in data["models"][model]["candidates"]:
                    watch[model, batch, ranks] = entry
                else:
                    report.setdefault("baseline_capacity_evidence", []).append(entry)
        data["capacity_watch"] = [watch[k] for k in sorted(watch)]
        if getattr(args, "foundation_window", None):
            from r3_window_fork import install_validated
            new_bodies, measurements = install_validated(stage, data, catalog, args.foundation_window)
            source_bodies.update(new_bodies)
            observations.extend(measurements)
            fork = read(stage / "foundation-fork.json")
            for record in report["tasks"]:
                if record["model"] == fork["model"] and record["status"] == "admitted":
                    if record["mode"] == "prefix":
                        record["transfer_as"] = "foundation_parent"
                    else:
                        record.update(status="engineering_only", reason="anchor belongs to the previous foundation")
        put(stage / "window-handoff.json", report)
        put(stage / "window-measurements.json", dict(profiles(observations), reservation_floors=floor))
        put(stage / "study.json", data)
        put(stage / "owners.json", owners)
        put(stage / "policy.json", old_policy)
        put(stage / "release.json", {"schema": "tide-r3-efs/v6"})
        inputs = selected_files(stage, data, catalog, owners)
        put(stage / "objects.json", inputs)
        (stage / "input-checksums.sha256").write_text(
            "".join(f"{h}  objects/sha256/{h}\n" for h in sorted(inputs))
        )
        summary = dict(
            old["summary"],
            formal_owners={NPU: len(owners)},
            native_scope={"excluded_original": len(data["native"])},
            segment_endpoints=sum(map(len, data["endpoints"].values())),
            paused=len(data["paused"]),
            object_count=len(inputs),
            object_bytes=sum(v["size"] for v in inputs.values()),
            warm_starts=len(data["warm_starts"]),
            window_tasks=dict(Counter(r["status"] for r in report["tasks"])),
        )
        put(
            stage / "release.json",
            dict(old, schema="tide-r3-efs/v6", source_release=V5, summary=summary, files=inventory(stage),
                 runq={**old["runq"], "module_overrides": {MODULE: PIN}}),
        )
        h = sha(stage / "release.json")
        final = root / RELEASE
        if final.exists():
            require(
                sha(final / "release.json") == h,
                "different v6 release already installed; use a fresh target root",
            )
        if not args.catalog_only:
            for d, entry in inputs.items():
                src = present_object(d, entry["size"], object_dirs, source_bodies)
                link_object(src, root / OBJECTS / d, d)
        if not final.exists():
            os.rename(stage, final)
        manifest = dict(schema="tide-r3-efs-run/v6", release=h, production=old["production"], deadline=None)
        bind(root / RUN / "manifest.json", manifest)
    answer = dict(release=h, root=str(root), catalog_only=args.catalog_only, **summary)
    if args.archive:
        answer.update(package(root, args.archive))
    return answer


def verify(root):
    import subprocess

    proc = subprocess.run(
        [sys.executable, "-B", str(root / RELEASE / "job.py"), "--run-dir", str(root / RUN), "--verify-all"],
        check=True,
        capture_output=True,
        text=True,
    )
    return json.loads(proc.stdout)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    ops = p.add_subparsers(dest="op", required=True)
    b = ops.add_parser("build", help="核验 v5 与窗口结果，冻结独立目标站发布")
    b.add_argument("--from-v5", type=Path, required=True)
    b.add_argument("--output", type=Path, required=True)
    b.add_argument("--object-dir", action="append", type=Path, help="每个文件以 SHA-256 命名，可重复")
    b.add_argument("--foundation-window", type=Path, help="附入双种子已验收的新基座窗口及原始父权重")
    b.add_argument(
        "--evidence",
        "--evidence-dir",
        dest="evidence_dir",
        type=Path,
        help="控制器和已完成本机窗口 jobs/ 所在目录",
    )
    b.add_argument(
        "--window-plan",
        "--window-manifest",
        type=Path,
        help="本机窗口的任务表与资源预约，默认在 evidence-dir/window.json",
    )
    b.add_argument(
        "--catalog-only", action="store_true", help="只生成发布与输入校验表，可在对象到齐后再次 build"
    )
    b.add_argument("--archive", type=Path, help="另行生成含所需全部正文的单个非压缩 .tar 及校验文件")
    a = ops.add_parser("pack", help="从已备齐对象的发布根生成独立单包")
    a.add_argument("--root", type=Path, required=True)
    a.add_argument("--archive", type=Path, required=True)
    base = ops.add_parser("pack-base", help="仅打包 c945 冻结材料、输入和首次初始化模板")
    base.add_argument("--root", type=Path, required=True)
    base.add_argument("--archive", type=Path, required=True)
    v = ops.add_parser("verify", help="从解包根回读程序与全部目标对象")
    v.add_argument("--root", type=Path, required=True)
    u = ops.add_parser("device-update", help="为已移交的 c9456142f2f5 制作 910B 系列和本机四卡分工入口")
    u.add_argument("--root", type=Path, required=True)
    u.add_argument("--output", type=Path, required=True, help="小包输出目录")
    u.add_argument("--archive", type=Path, help="供已解包站点直接下载的 .tar.gz 更新包")
    u.add_argument("--full-archive", type=Path, help="生成可在新 EFS 根一次解开的完整 .tar，包含全部冻结输入")
    u.add_argument("--program-archive", type=Path, help="生成只需替换 r3-program 的程序小包")
    cumulative = ops.add_parser("cumulative-update", help="从原始 c945 直接发布单个可跳版安装的 Python 文件")
    cumulative.add_argument("--root", type=Path, required=True, help="原始 c945 解包根目录")
    cumulative.add_argument("--output", type=Path, required=True, help="交付目录")
    cumulative.add_argument("--runq-manifest", type=Path, help="新版冻结作业采用的 maflow runq 发行清单")
    cumulative.add_argument("--revision", type=int, required=True, help="累计修订号，例如 1")
    args = p.parse_args()
    if args.op == "cumulative-update":
        from r3_c945_package import build as build_update
        print(json.dumps(build_update(args.root, args.output, args.revision, args.runq_manifest), indent=2))
        return
    if args.op == "pack-base":
        from r3_window_split import base_package
        print(json.dumps(base_package(args.root, args.archive), indent=2))
        return
    if args.op == "device-update":
        from r3_window_device_update import build_device_update, direct_package, full_package
        release = args.root / RELEASE
        result = build_device_update(release, args.output)
        if args.archive:
            result["archive"] = direct_package(release, Path(result["file"]), args.archive)
        if args.full_archive:
            result["full_archive"] = full_package(args.root, Path(result["file"]), args.full_archive)
        if args.program_archive:
            from r3_window_split import program_package
            result["program_archive"] = program_package(Path(result["file"]), args.program_archive)
        print(json.dumps(result, indent=2))
        return
    if args.op == "build" and args.catalog_only and args.archive:
        p.error("归档需要输入对象正文")
    result = (
        build(args)
        if args.op == "build"
        else package(args.root.resolve(), args.archive)
        if args.op == "pack"
        else verify(args.root.resolve())
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
