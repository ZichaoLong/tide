"""Run one rank of a bounded, isolated local NPU development window with the frozen v5 trainer."""

import argparse
import fcntl
import hashlib
import importlib.util
import json
import math
import os
import re
import signal
import socket
import sys
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

MI = 2**20
SCREEN = MI + MI // 8
ANCHOR = 2 * MI - MI // 8
SEEDS = (2026112001, 2026112002)
SITE = "local-window-npu"
SCHEMA = "tide-r3-local-window-result/v1"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_bytes())


def wire(value):
    return (
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
    ).encode()


def digest(value):
    return hashlib.sha256(wire(value)).hexdigest()


def file_sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


def fingerprint(value):
    return isinstance(value, str) and re.fullmatch("[a-f0-9]{64}", value) is not None


def identifier(value):
    require(
        isinstance(value, str) and re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,190}", value),
        "invalid local task ID",
    )
    return value


def publish(path, value, *, replace=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not replace and path.exists():
        require(read(path) == value, "conflicting record " + str(path))
        return
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        tmp = Path(stream.name)
        try:
            stream.write(wire(value))
            stream.flush()
            os.fsync(stream.fileno())
            if replace:
                os.replace(tmp, path)
            else:
                try:
                    os.link(tmp, path)
                except FileExistsError:
                    require(read(path) == value, "conflicting concurrent record " + str(path))
            fd = os.open(path.parent, os.O_DIRECTORY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
        finally:
            tmp.unlink(missing_ok=True)


def relative_path(root, value):
    parts = Path(value)
    require(not parts.is_absolute() and ".." not in parts.parts, "checkpoint path must be relative to window")
    path = (root / parts).resolve()
    require(path.is_relative_to(root.resolve()), "checkpoint path escaped window")
    return path


def plan_for(spec, release):
    base = release / "payload/bases" / spec["source"] / "base.json"
    require(file_sha(base) == spec["source_manifest"], "different frozen base")
    manifest = read(base)
    files = dict(manifest["files"])
    tasks = {}
    for key, task in spec["tasks"].items():
        name = "tasks/" + identifier(key) + ".json"
        h = digest(task)
        tasks[key] = {"path": name, "fingerprint": h}
        files[name] = {"size": len(wire(task)), "sha256": h}
    freeze = {**manifest, "schema": "tide-portable/v1", "files": files, "tasks": tasks}
    return {**spec, "tasks": {k: r["fingerprint"] for k, r in tasks.items()}, "freeze_sha256": digest(freeze)}


def scientific_input(job, release):
    mode = job["mode"]
    require(
        mode in ("prefix", "probe", "screen", "anchor") and job["seed"] in SEEDS,
        "only development seeds may enter the window",
    )
    identifier(job["id"])
    b = job["binding"]
    require(fingerprint(b), "invalid model binding")
    release_files = read(release / "release.json")["files"]
    require(
        file_sha(release / "study.json") == release_files["study.json"]["sha256"], "different frozen study"
    )
    study = read(release / "study.json")
    row = study["models"][job["model"]]
    require(row.get("development_binding", row["binding"]) == b, "different development binding")
    path = release / "specs" / (b + ".json")
    require(
        file_sha(path) == release_files[f"specs/{b}.json"]["sha256"] == b, "different frozen model recipe"
    )
    spec = read(path)
    require(spec["model"] == job["model"], "model does not match binding")
    c = spec["cases"][job["case"]]
    task = spec["tasks"][c["task"]]
    require(
        task["seed"] == job["seed"] and task.get("allow_confirmation") is False,
        "different development exposure",
    )
    index = SEEDS.index(task["seed"])
    batch, ranks = c["batch"], c["ranks"]
    require(
        (job["batch"], job["ranks"], job["threads_per_rank"]) == (batch, ranks, c["threads"])
        and spec["original_batch"] == task["batch_size"]
        and task["sequence_length"] == 128
        and task["stream_chunks"] == 4,
        "different frozen batch, rank or thread contract",
    )
    if mode == "prefix":
        require(
            job["case"] == f"s{index}-prefix" and c["kind"] == "prefix" and ranks == 1 and c["target"] == MI,
            "expected the registered single-rank development prefix",
        )
        # A saved original v5 prefix can already cover part of this job.
        original = study["paused"].get(b + "/" + job["case"])
        start = (original or {}).get("tokens", c["start"])
        require(job["start_tokens"] == start, "unrelated prefix start")
        target = MI
    else:
        require(
            job["case"] == f"s{index}-g{batch}r{ranks}" and c["kind"] == "development" and c["start"] == MI,
            "expected a registered development arm",
        )
        maximum = max([spec["original_batch"], *(n for n, _ in spec["candidates"])])
        target = {"probe": MI + 8 * maximum * 128, "screen": SCREEN, "anchor": ANCHOR}[mode]
        start = SCREEN if mode == "anchor" else MI
        require(job["start_tokens"] == start, "a window must start at its matched development checkpoint")
    require(
        job["target_tokens"] == target
        and job["eval_tokens"] == (0 if mode == "anchor" else 16384)
        and (target - c["start"]) % (batch * 128 * 4) == 0,
        "wrong development window or selection size",
    )
    lineage(job, study, c)
    return study, spec, c


def lineage(job, study, case):
    """Derive ancestors from the frozen recipe, including a screen's own dynamic prefix."""
    mode, binding, name = job["mode"], job["binding"], job["case"]
    require(job["id"] == f"{mode}-{binding[:12]}-{name}", "different local work order ID")
    prefix_id, screen_id = None, None
    hashes = []
    archived = None
    prefix_name = case.get("prefix_case")
    if prefix_name:
        archived = study["endpoints"].get(binding, {}).get(f"{prefix_name}@{MI}")
        if archived:
            ep = archived["endpoint"]
            require(
                ep["tokens"] == MI
                and ep["seed"] == job["seed"]
                and ep["world"] == 1
                and ep["case"] == prefix_name,
                "frozen prefix belongs to another trajectory",
            )
            hashes = [ep["checkpoints"][0]["sha256"]]
        else:
            prefix_id = f"prefix-{binding[:12]}-{prefix_name}"
    elif case.get("parent"):
        require(case["parent"]["tokens"] == case["start"], "frozen parent is at a different exposure")
        hashes = [case["parent"]["sha256"]]
    deps = [prefix_id] if prefix_id else []
    if mode == "prefix":
        saved = study["paused"].get(f"{binding}/{name}")
        if saved:
            hashes = [p["sha256"] for p in saved["ranks"]]
    if mode == "anchor":
        screen_id = f"screen-{binding[:12]}-{name}"
        deps, hashes = [screen_id], []
    require(
        job["dependencies"] == deps
        and job["input_checkpoints"] == hashes
        and job.get("prefix_job") == (prefix_id if mode != "anchor" else None)
        and job.get("screen_job") == screen_id,
        "undeclared or incorrect checkpoint inputs",
    )
    return prefix_id, screen_id, archived


def plan_identity(job, spec, release):
    plan = plan_for(spec, release)
    science = digest(plan)
    if job["mode"] == "probe":
        plan = {
            **plan,
            "engineering_only": {"task": job["id"], "science": science, "limit": job["target_tokens"]},
        }
    return science, plan


def physical_group(parts, world, *, generation=None):
    require(
        type(world) is int
        and world > 0
        and len(parts) == world
        and fingerprint(parts[0]["coverage"])
        and fingerprint(parts[0]["parameters"])
        and all(
            p["tokens"] == parts[0]["tokens"]
            and p["coverage"] == parts[0]["coverage"]
            and p["parameters"] == parts[0]["parameters"]
            and p["generation"] == parts[0]["generation"]
            and fingerprint(p["sha256"])
            for p in parts
        ),
        "incomplete same-generation rank set",
    )
    if generation is not None:
        require(parts[0]["generation"] == generation, "rank set belongs to another window generation")


def receipt_file(run, job_id):
    return run / "jobs" / identifier(job_id) / "result.json"


def upstream_result(run, release, job, dep, mode):
    source = read(receipt_file(run, dep))
    upstream = source["work_order"]
    require(
        upstream["id"] == dep
        and upstream["mode"] == mode
        and upstream["seed"] == job["seed"]
        and upstream["binding"] == job["binding"]
        and upstream["model"] == job["model"],
        "unrelated upstream work order",
    )
    return checked_result(run, upstream, release, check_bodies=False, value=source)


def checked_result(run, job, release, *, check_bodies, value=None):
    result = value if value is not None else read(receipt_file(run, job["id"]))
    study, spec, case = scientific_input(job, release)
    science, plan = plan_identity(job, spec, release)
    window_plan = digest(plan)
    require(
        result["schema"] == SCHEMA
        and result["release"] == file_sha(release / "release.json")
        and result["task"] == job["id"]
        and result["work_order"] == job
        and result["task_sha256"] == digest(job)
        and result["status"] == "completed"
        and type(result["run_generation"]) is int
        and result["run_generation"] > 0
        and result["plan"] == science
        and result["execution_plan"] == window_plan
        and result["tokens"] == job["target_tokens"]
        and all(result[k] == job[k] for k in ("mode", "model", "binding", "case", "seed", "batch", "ranks")),
        "result belongs to a different work order",
    )
    records = result["records"]
    resume = records["resume.json"]
    require(
        resume["plan"] == result["execution_plan"]
        and resume["case"] == job["case"]
        and resume["tokens"] == result["tokens"],
        "unrelated resume manifest",
    )
    physical_group(resume["ranks"], job["ranks"], generation=result["run_generation"])
    require(len(result["checkpoints"]) == job["ranks"], "missing checkpoint bodies")
    task = spec["tasks"][case["task"]]
    quantum = math.lcm(task["batch_size"], job["batch"]) * 128 * 4
    switch = ((case["start"] + quantum - 1) // quantum) * quantum
    steps = switch // (128 * task["batch_size"]) + (result["tokens"] - switch) // (128 * job["batch"])
    done_keys = {
        "plan": window_plan,
        "case": job["case"],
        "parent": result["parent"],
        "tokens": result["tokens"],
        "seed": job["seed"],
        "batch": job["batch"],
        "world": job["ranks"],
        "steps": steps,
    }
    rank_reports = [records[done_tag(case, result["tokens"], rank)] for rank in range(job["ranks"])]
    for rank, (part, body) in enumerate(zip(resume["ranks"], result["checkpoints"])):
        done = rank_reports[rank]
        usage = done["window_usage"]
        saved = part["window_usage"]
        require(
            body["rank"] == rank
            and body["sha256"] == part["sha256"]
            and body["path"] == part["path"]
            and part["task_id"] == case["task"]
            and fingerprint(part["state_sha256"])
            and part["state_sha256"] == body["state_sha256"]
            and part["tokens"] == resume["tokens"]
            and part["coverage"] == resume["coverage"]
            and type(body["size"]) is int
            and body["size"] > 0
            and all(done[k] == v for k, v in done_keys.items())
            and done["rank"] == rank
            and done["generation"] == result["run_generation"]
            and done["allocation"] == rank_reports[0]["allocation"]
            and math.isfinite(done["elapsed_seconds"])
            and done["elapsed_seconds"] > 0
            and done["runtime"] == spec["cloud_runtime"] == done["execution_profile"]["runtime"]
            and done["execution_profile"] == part["execution_profile"]
            and saved["task"] == usage["task"] == job["id"]
            and all(saved[k] == usage[k] for k in ("begin", "end", "seconds"))
            and usage["peak_hbm_bytes"]
            >= max(saved["peak_hbm_bytes"], done["memory"]["npu_peak_reserved_bytes"])
            and usage["peak_ram_bytes"] >= max(saved["peak_ram_bytes"], done["memory"]["cpu_rss_peak_bytes"]),
            "checkpoint metadata differs",
        )
        path = relative_path(run, body["path"])
        expected = (
            Path("jobs")
            / job["id"]
            / "generations"
            / str(result["run_generation"])
            / "models"
            / job["binding"]
            / "out"
            / job["case"]
            / "checkpoints"
        )
        require(
            path.relative_to(run) == expected / f"g{result['run_generation']}-t{result['tokens']}-r{rank}.pt",
            "body belongs to another task, generation or rank",
        )
        if check_bodies:
            require(
                path.stat().st_size == body["size"] and file_sha(path) == part["sha256"],
                "checkpoint absent or changed",
            )
    prefix_id, screen_id, archived = lineage(job, study, case)
    require(
        result["prefix_job"] == prefix_id and result["screen_job"] == screen_id,
        "different upstream trajectory",
    )
    if case.get("parent"):
        require(result["parent"] == case["parent"]["sha256"], "original parent digest differs")
    elif case.get("prefix_case"):
        if prefix_id:
            p = upstream_result(run, release, job, prefix_id, "prefix")
            require(
                p["mode"] == "prefix"
                and p["plan"] == science
                and p["seed"] == job["seed"]
                and p["case"] == case["prefix_case"]
                and p["tokens"] == MI,
                "prefix ancestry differs",
            )
        else:
            p = archived["endpoint"]
            require(p["plan"] == science, "archived prefix plan differs")
        require(result["parent"] == p["checkpoints"][0]["sha256"], "different shared prefix")
    else:
        require(job["mode"] == "prefix" and result["parent"] is None, "expected a fresh development prefix")
    if job["mode"] == "anchor":
        require(
            result["endpoint"] is None and not any(k.startswith("selection-") for k in records),
            "anchor carries an endpoint",
        )
        screen = upstream_result(run, release, job, screen_id, "screen")
        require(
            screen["mode"] == "screen"
            and screen["case"] == job["case"]
            and screen["plan"] == science
            and screen["parent"] == result["parent"]
            and result["screen_ancestry"] == screen_ancestry(screen),
            "different upstream screening trajectory",
        )
    else:
        ep = result["endpoint"]
        ev = records[f"selection-{result['tokens']}.json"]
        sel = ev["selection"]
        profiles = [p["execution_profile"] for p in resume["ranks"]]
        seconds = max(r["elapsed_seconds"] for r in rank_reports)
        require(
            ep["checkpoints"] == resume["ranks"]
            and ep["coverage"] == ev["coverage"] == resume["coverage"]
            and all(ep[k] == ev[k] == v for k, v in done_keys.items())
            and ep["model"] == job["model"]
            and ev["rank"] == 0
            and ev["execution_profile"] == profiles[0]
            and ep["execution_profiles"] == profiles
            and ep["backend"] == "npu"
            and ep["loop_seconds"] == seconds
            and ep["rate"] == (result["tokens"] - case["start"]) / max(seconds, 0.001)
            and ep["peak_mib"] == max(r["memory"]["npu_peak_reserved_bytes"] / 2**20 for r in rank_reports)
            and ep["peak_ram_mib"] == max(r["memory"]["cpu_rss_peak_bytes"] / 2**20 for r in rank_reports)
            and ep["runq"]
            == [{"job": r["allocation"], "id": r["job"], "chip": r["chip"]} for r in rank_reports]
            and ep["stream_rng"] == ev["stream_rng"]
            and fingerprint(ep["stream_rng"])
            and ep["parent"] == result["parent"]
            and ep["tokens"] == result["tokens"]
            and ep["plan"] == digest(plan)
            and sel["split"] == "selection"
            and sel["tokens"] == ep["selection_tokens"] == 16384
            and sel["status"] == "completed"
            and sel["seconds"] > 0
            and math.isfinite(sel["seconds"])
            and sel["nll"] == ep["nll"]
            and math.isfinite(sel["nll"]),
            "incomplete development endpoint",
        )
        if job["mode"] == "prefix":
            prefix = records["prefix.json"]
            require(
                prefix["plan"] == science
                and prefix["tokens"] == MI
                and all(
                    prefix["checkpoint"][k] == resume["ranks"][0][k]
                    for k in ("sha256", "path", "state_sha256", "task_id", "execution_profile")
                ),
                "unrelated prefix receipt",
            )
    m = measurements(job, case, records, result["tokens"])
    require(result["measurements"] == m, "window measurements differ from rank receipts")
    return result


def validate_result(run, job, release, *, check_bodies=True):
    """Validate a portable local receipt against its original task, source, rank set and table."""
    return checked_result(Path(run).resolve(), job, Path(release).resolve(), check_bodies=check_bodies)


def screen_ancestry(result):
    require(result["tokens"] == SCREEN, "not the frozen screening endpoint")
    return {
        "plan": result["plan"],
        "case": result["case"],
        "tokens": SCREEN,
        "coverage": result["records"]["resume.json"]["coverage"],
        "states": [p["state_sha256"] for p in result["checkpoints"]],
    }


def done_tag(case, limit, rank):
    return f"done-{rank}.json" if limit == case["target"] else f"done-{limit}-{rank}.json"


def measurements(job, case, records, tokens):
    usage = []
    world = job["ranks"]
    duration = []
    begin = None
    runtime = None
    for rank in range(world):
        done = records[done_tag(case, tokens, rank)]
        profile = done["execution_profile"]
        measurement = done["window_usage"]
        if rank == 0:
            begin, runtime = measurement["begin"], profile["runtime"]
        require(
            done["rank"] == rank
            and done["world"] == world
            and done["tokens"] == tokens
            and type(done["chip"]) is int
            and done["chip"] >= 0
            and profile["backend"] == "npu"
            and profile["intraop"]
            == profile["requested_threads"]
            == profile["threads"]
            == job["threads_per_rank"]
            and profile["interop"] == 1
            and profile["runtime"] == runtime
            and profile["site"] == SITE
            and measurement["begin"] == begin
            and measurement["end"] == tokens
            and all(
                type(measurement[k]) is int and measurement[k] > 0
                for k in ("peak_hbm_bytes", "peak_ram_bytes")
            )
            and measurement["seconds"] > 0
            and math.isfinite(measurement["seconds"]),
            "incomplete rank measurements",
        )
        usage.append(
            {
                "rank": rank,
                "chip": done["chip"],
                "train_seconds": measurement["seconds"],
                "peak_hbm_mib": measurement["peak_hbm_bytes"] / 2**20,
                "peak_ram_mib": measurement["peak_ram_bytes"] / 2**20,
            }
        )
        if "peak_allocated_bytes" in measurement:
            allocated = measurement["peak_allocated_bytes"]
            require(type(allocated) is int and 0 < allocated <= measurement["peak_hbm_bytes"],
                    "invalid allocated HBM peak")
            usage[-1]["peak_allocated_mib"] = allocated / 2**20
        duration.append(measurement["seconds"])
    require(
        len({r["chip"] for r in usage}) == world and begin == job["start_tokens"] and begin < tokens,
        "wrong rank placement or zero measured exposure",
    )
    selection = records.get(f"selection-{tokens}.json", {}).get("selection", {})
    return {
        "site": SITE,
        "runtime": runtime,
        "timing_basis": "synchronized training steps, slowest cumulative rank",
        "train_tokens": tokens - begin,
        "train_seconds": max(duration),
        "train_tps": (tokens - begin) / max(duration),
        "selection_tokens": selection.get("tokens", 0),
        "selection_seconds": selection.get("seconds", 0),
        "peak_hbm_mib_per_rank": max(r["peak_hbm_mib"] for r in usage),
        "peak_ram_mib_per_rank": max(r["peak_ram_mib"] for r in usage),
        "rank_usage": usage,
    }


class Window:
    def __init__(self, job, root, generation, deadline):
        self.job, self.root, self.generation, self.deadline = job, root, generation, deadline
        self.mode, self.selection = job["mode"], job["eval_tokens"]
        self.paused = False
        self.signalled = False
        self.updates = 0
        self.restart_at = None
        self.save_interval = 8 * job["batch"] * 128 * 4

    def case(self, case):
        return {**case, "milestones": [self.job["target_tokens"]]}

    def signal(self, *_):
        self.signalled = True
        worker = sys.modules.get("pilotlab.worker3")
        if worker is not None:
            worker.STOP = True

    def stopping(self):
        return (self.signalled or time.time() >= self.deadline
                or (self.restart_at is not None and self.updates >= self.restart_at))

    def begin(self, task, dev, rank, world, tokens, part):
        self.dev, self.rank, self.world = dev, rank, world
        if self.job.get("verify_restart_after_updates"):
            quantum = self.job["batch"] * task["sequence_length"]
            boundary = self.job["start_tokens"] + self.job["verify_restart_after_updates"] * quantum
            if tokens < boundary:
                self.restart_at = (boundary - tokens) // quantum
        old = (part or {}).get("window_usage")
        if old and old["task"] == self.job["id"]:
            require(
                old["end"] == tokens and old["begin"] <= tokens and old["seconds"] >= 0,
                "different checkpoint timing",
            )
            self.start, self.seconds = old["begin"], old["seconds"]
            self.hbm, self.ram = old["peak_hbm_bytes"], old["peak_ram_bytes"]
            self.allocated = old.get("peak_allocated_bytes", 0)
        else:
            self.start, self.seconds, self.hbm, self.ram, self.allocated = tokens, 0.0, 0, 0, 0
        require(tokens >= self.job["start_tokens"], "restored state predates declared exposure")

    def any_rank(self, condition):
        if self.world == 1:
            return bool(condition)
        import torch
        import torch.distributed as dist

        x = torch.tensor([int(condition)], dtype=torch.int32, device=self.dev)
        dist.all_reduce(x, op=dist.ReduceOp.MAX)
        return bool(x.item())

    def add_step(self, start):
        self.seconds += time.monotonic() - start
        self.updates += 1

    def measured(self, tokens, worker):
        m = worker.device_memory(self.dev)
        self.hbm = max(self.hbm, m["npu_peak_reserved_bytes"])
        self.allocated = max(self.allocated, m.get("npu_peak_allocated_bytes", 0))
        self.ram = max(self.ram, m["cpu_rss_peak_bytes"])
        sample = {
            "task": self.job["id"],
            "begin": self.start,
            "end": tokens,
            "seconds": self.seconds,
            "peak_hbm_bytes": self.hbm,
            "peak_ram_bytes": self.ram,
        }
        result = {"window_usage": sample}
        if self.allocated:
            sample["peak_allocated_bytes"] = self.allocated
        if self.mode == "screen":
            result["efs_timing"] = {
                "site": SITE,
                "begin": MI,
                "end": SCREEN,
                "seconds": self.seconds,
                "measured_to": tokens,
            }
        return result

    def progress(self, tokens, steps, limit):
        publish(
            self.root / "progress.json",
            {
                "task": self.job["id"],
                "generation": self.generation,
                "rank": 0,
                "tokens": tokens,
                "steps": steps,
                "target": limit,
                "state": "paused" if self.paused else "running",
                "at": time.time(),
            },
            replace=True,
        )

    def pause(self, tokens, steps):
        self.paused = True
        if self.rank == 0:
            self.progress(tokens, steps, self.job["target_tokens"])
        raise InterruptedError("local window stopped at a complete checkpoint boundary")


def existing_state(row, base, limit, *, local_checkpoint_dir=None):
    """Rebase an existing, complete and immutable rank manifest to this workspace."""
    parts = []
    require(len(row["ranks"]) > 0 and row["tokens"] <= limit, "resume starts after requested endpoint")
    physical_group(row["ranks"], len(row["ranks"]))
    for r in row["ranks"]:
        h = r["sha256"]
        if local_checkpoint_dir is not None:
            # All checkpoint bodies of this previous generation are local to its out/case.
            path = local_checkpoint_dir / Path(r["path"]).name
        elif base is not None:
            path = base / h
        else:
            raise ValueError("missing checkpoint source")
        require(path.is_file() and file_sha(path) == h, "missing or damaged checkpoint " + h)
        parts.append({**r, "path": str(path)})
    return {**row, "ranks": parts}


def find_recovery(root, generation, job, science, run, objects, study):
    b, case = job["binding"], job["case"]
    generations = root / "generations"
    rejected = []

    def report(source):
        if rejected:
            publish(generations / str(generation) / "recovery.json", {"source": source, "rejected": rejected})

    for d in sorted(
        (p for p in generations.iterdir() if p.name.isdigit() and int(p.name) < generation),
        key=lambda p: int(p.name),
        reverse=True,
    ):
        out = d / "models" / b / "out" / case
        for fname in ("resume.json", "resume-previous.json"):
            r = out / fname
            if not r.is_file():
                continue
            try:
                row = read(r)
                require(
                    row["plan"] == science and row["case"] == case and len(row["ranks"]) == job["ranks"],
                    "different interrupted trajectory",
                )
                # Imported starters may belong to another generation or to the preceding screen.
                if not any(p.get("window_usage", {}).get("task") == job["id"] for p in row["ranks"]):
                    continue
                if all(p["generation"] != int(d.name) for p in row["ranks"]):
                    continue
                physical_group(row["ranks"], job["ranks"], generation=int(d.name))
                require(
                    job["start_tokens"] <= row["tokens"] <= job["target_tokens"]
                    and all(
                        p["window_usage"]["task"] == job["id"]
                        and p["window_usage"]["end"] == p["tokens"] == row["tokens"]
                        and p["coverage"] == row["coverage"]
                        and fingerprint(p["state_sha256"])
                        and Path(p["path"]).name == f"g{d.name}-t{row['tokens']}-r{i}.pt"
                        for i, p in enumerate(row["ranks"])
                    ),
                    "interrupted rank or exposure differs",
                )
                state = existing_state(
                    row, None, job["target_tokens"], local_checkpoint_dir=out / "checkpoints"
                )
                report(str(r.relative_to(root)))
                return state
            except (OSError, ValueError, TypeError, KeyError) as err:
                rejected.append({"path": str(r.relative_to(root)), "reason": str(err)})
    report("original work-order input")
    if job["mode"] == "anchor":
        prior = read(receipt_file(run, job["screen_job"]))
        row = prior["records"]["resume.json"]
        parts = [{**r, "path": str(relative_path(run, r["path"]))} for r in row["ranks"]]
        return {**row, "ranks": parts}
    if job["mode"] == "prefix":
        historic = study["paused"].get(b + "/" + case)
        if historic and historic["tokens"] < job["target_tokens"]:
            require(
                historic["plan"] == science
                and historic["case"] == case
                and len(historic["ranks"]) == job["ranks"],
                "v5 prefix checkpoint does not match frozen plan",
            )
            return existing_state(historic, objects, job["target_tokens"])
    return None


def prepare_generation(run, release, objects, job, rows, generation):
    from tide_calibration_node import prepare

    root = receipt_file(run, job["id"]).parent
    study, spec, case = scientific_input(job, release)
    science, exec_plan = plan_identity(job, spec, release)
    b = job["binding"]
    prefix_id, screen_id, archived = lineage(job, study, case)
    parent_results = {}
    for dep in dict.fromkeys(d for d in (prefix_id, screen_id) if d):
        require(dep in rows, "unregistered checkpoint dependency")
        parent_results[dep] = validate_result(run, rows[dep], release)
    if job["mode"] == "anchor":
        parent = parent_results[job["screen_job"]]
        require(
            parent["mode"] == "screen"
            and parent["case"] == job["case"]
            and parent["plan"] == science
            and parent["tokens"] == SCREEN
            and parent["seed"] == job["seed"],
            "anchor needs screening from this arm",
        )
    inputs = {h: objects / h for h, row in read(release / "objects.json").items() if "data" in row["roles"]}
    cached = prepare(release, None, run / "cache", spec, b, release / "worker", local_inputs=inputs)
    require(file_sha(cached / "plan.json") == science, "hydrated model differs from its frozen trajectory")
    dest = root / "generations" / str(generation)
    area = dest / "models" / b
    area.mkdir(parents=True, exist_ok=True)
    publish(area / "spec.json", spec)
    publish(area / "plan.json", exec_plan)
    if not (area / "frozen").exists():
        (area / "frozen").symlink_to(cached / "frozen", target_is_directory=True)
    publish(dest / "task.json", {"backend": "npu", "threads": job["threads_per_rank"]})
    execution = digest(exec_plan)
    out = area / "out" / job["case"]
    out.mkdir(parents=True, exist_ok=True)
    if case.get("parent"):
        parent = case["parent"]
        h = parent["sha256"]
        require(
            file_sha(objects / h) == h and (objects / h).stat().st_size == parent["size"],
            "unexpected frozen development parent",
        )
        reference = area / "objects" / (h + ".pt")
        reference.parent.mkdir(parents=True, exist_ok=True)
        if not reference.exists():
            reference.symlink_to(objects / h)
    elif case.get("prefix_case"):
        if prefix_id:
            receipt = parent_results[prefix_id]
            require(
                receipt["mode"] == "prefix"
                and receipt["case"] == case["prefix_case"]
                and receipt["plan"] == science
                and receipt["tokens"] == MI
                and receipt["seed"] == job["seed"],
                "shared prefix belongs to another seed or input",
            )
            ref = receipt["records"]["prefix.json"]["checkpoint"]
            path = relative_path(run, ref["path"])
        else:
            pre = archived["records"]["prefix.json"]
            require(
                pre["plan"] == science
                and pre["tokens"] == MI
                and archived["endpoint"]["seed"] == job["seed"]
                and pre["checkpoint"]["sha256"] == archived["endpoint"]["checkpoints"][0]["sha256"],
                "wrong imported development prefix",
            )
            ref = pre["checkpoint"]
            path = objects / ref["sha256"]
            require(file_sha(path) == ref["sha256"], "missing canonical prefix weight")
        publish(
            area / "out" / case["prefix_case"] / "prefix.json",
            {"plan": execution, "tokens": MI, "checkpoint": {**ref, "path": str(path)}},
        )
    recovery = find_recovery(root, generation, job, execution, run, objects, study)
    if recovery:
        publish(out / "resume.json", recovery)
    return {
        "plan": science,
        "execution_plan": execution,
        "area": str(area),
        "prefix_job": prefix_id,
        "screen_job": screen_id,
    }


def complete(run, release, job, setup, generation):
    from tide_calibration_node import endpoint

    root = receipt_file(run, job["id"]).parent
    area = Path(setup["area"])
    case = read(area / "spec.json")["cases"][job["case"]]
    out = area / "out" / job["case"]
    end = job["target_tokens"]
    records = {"resume.json": read(out / "resume.json")}
    ranks = records["resume.json"]["ranks"]
    physical_group(ranks, job["ranks"], generation=generation)
    require(all(p["tokens"] == end for p in ranks), "checkpoint is not at the requested window endpoint")
    bodies = []
    for i, part in enumerate(ranks):
        p = Path(part["path"])
        part["path"] = str(p.relative_to(run))
        bodies.append(
            {k: part[k] for k in ("path", "sha256", "state_sha256")} | {"rank": i, "size": p.stat().st_size}
        )
        name = done_tag(case, end, i)
        records[name] = read(out / name)
    ep = None
    if job["mode"] != "anchor":
        n = f"selection-{end}.json"
        records[n] = read(out / n)
        ep = endpoint(area, job["case"], end)
        require(ep and ep["plan"] == setup["execution_plan"], "different local endpoint")
        ep = {**ep, "checkpoints": ranks}
        if job["mode"] == "prefix":
            p = read(out / "prefix.json")
            records["prefix.json"] = {**p, "checkpoint": {**p["checkpoint"], "path": ranks[0]["path"]}}
    result = {
        "schema": SCHEMA,
        "status": "completed",
        "task": job["id"],
        "work_order": job,
        "task_sha256": digest(job),
        "mode": job["mode"],
        "model": job["model"],
        "binding": job["binding"],
        "case": job["case"],
        "seed": job["seed"],
        "batch": job["batch"],
        "ranks": job["ranks"],
        "tokens": end,
        "release": file_sha(release / "release.json"),
        "run_generation": generation,
        "plan": setup["plan"],
        "execution_plan": setup["execution_plan"],
        "prefix_job": setup["prefix_job"],
        "screen_job": setup["screen_job"],
        "parent": records[done_tag(case, end, 0)]["parent"],
        "records": records,
        "endpoint": ep,
        "measurements": measurements(job, case, records, end),
        "checkpoints": bodies,
    }
    if job["mode"] == "anchor":
        result["screen_ancestry"] = screen_ancestry(read(receipt_file(run, job["screen_job"])))
    checked_result(run, job, release, check_bodies=True, value=result)
    with (root / ".generation.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        require(read(root / "generation.json")["generation"] == generation, "stale attempt cannot publish")
        publish(root / "result.json", result)
        publish(
            root / "progress.json",
            {
                "task": job["id"],
                "generation": generation,
                "tokens": end,
                "target": end,
                "state": "completed",
                "at": time.time(),
            },
            replace=True,
        )


def wait_for(paths, deadline, *, stopped=None, failed=None):
    while not all(p.is_file() for p in paths):
        if failed is not None and failed.is_file():
            raise RuntimeError(read(failed)["error"])
        if stopped and stopped():
            return False
        if time.time() >= deadline:
            raise TimeoutError("local rank group did not arrive before the window closed")
        time.sleep(0.2)
    return True


@contextmanager
def admission(root, generation, rank):
    # A writer for an old generation never writes the new generation's manifest.
    # Keep one live process per rank; record the generation high-water mark under
    # a short common lock and reject delayed peers from retired attempts.
    root.mkdir(parents=True, exist_ok=True)
    with (
        (root / f".rank-{rank}.lock").open("a") as owner,
        (root / ".generation.lock").open("a") as lock,
        (root / ".active-group.lock").open("a") as active,
    ):
        fcntl.flock(owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(lock, fcntl.LOCK_EX)
        marker = root / "generation.json"
        high = read(marker)["generation"] if marker.is_file() else 0
        require(generation >= high and generation > 0, "stale worker generation")
        if high != generation and not (root / "result.json").is_file():
            # A different rank of the previous generation may still be alive.
            fcntl.flock(active, fcntl.LOCK_EX | fcntl.LOCK_NB)
            publish(marker, {"generation": generation}, replace=True)
        fcntl.flock(active, fcntl.LOCK_SH)
        fcntl.flock(lock, fcntl.LOCK_UN)
        yield


def run_rank(args):
    run, release, objects = (p.resolve(strict=True) for p in (args.work_dir, args.release, args.objects))
    manifest = read(args.manifest)
    release_hash = file_sha(release / "release.json")
    require(
        manifest["schema"] == "tide-r3-local-window/v1" and manifest["source_release"] == release_hash,
        "wrong work order or source release",
    )
    rows = {identifier(r["id"]): r for r in manifest["tasks"]}
    require(len(rows) == len(manifest["tasks"]), "duplicate window task")
    job = rows[args.task]
    here = Path(__file__).resolve().parent
    files = read(release / "release.json")["files"]
    expected = {name for name in files if name.startswith("worker/") and name.endswith(".py")}
    actual = {str(path.relative_to(release)) for path in (release / "worker").glob("*.py")}
    require(expected and actual == expected, "missing or unexpected module in frozen runtime")
    for name in sorted(expected):
        require(file_sha(release / name) == files[name]["sha256"], "different frozen runtime " + name)
    sys.path[:0] = [str(release / "worker"), str(release)]
    import runtime_migration3 as migration

    module = importlib.util.spec_from_file_location("r3_window_segmented", here / "tide_segmented_worker.py")
    segmented = importlib.util.module_from_spec(module)
    module.loader.exec_module(segmented)
    rank = int(os.environ["RUNQ_RANK"])
    world = int(os.environ["RUNQ_WORLD_SIZE"])
    require(
        os.environ["RUNQ_DEVICE"] == "npu:0"
        and world == job["ranks"]
        and 0 <= rank < world
        and int(os.environ["RUNQ_THREADS"]) == job["threads_per_rank"]
        and os.environ["RUNQ_JOB_ID"].isdigit(),
        "incorrect account rank grant",
    )
    alloc = migration.active_allocation()
    require(
        alloc["kind"] == "efs"
        and alloc["site"] == SITE
        and alloc["host"] == socket.gethostname()
        and alloc["release"] == release_hash,
        "wrong local target-stack allocation",
    )
    os.environ["TIDE_R3_SITE"] = SITE
    root = receipt_file(run, job["id"]).parent
    g = args.generation
    group = root / "generations" / str(g)
    window = Window(job, root, g, args.deadline_unix)
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, window.signal)
    with admission(root, g, rank):
        publish(
            root / "identity.json",
            {"task": digest(job), "release": release_hash, "work_order": file_sha(args.manifest)},
        )
        if (root / "result.json").is_file():
            validate_result(run, job, release, check_bodies=False)
            return

        def stop_before_training():
            if not window.stopping():
                return False
            if rank == 0:
                publish(
                    root / "progress.json",
                    {
                        "task": job["id"],
                        "generation": g,
                        "state": "paused",
                        "target": job["target_tokens"],
                        "at": time.time(),
                    },
                    replace=True,
                )
            return True

        if stop_before_training():
            return
        arrivals = group / "arrivals"
        receipt = {
            "rank": rank,
            "chip": int(os.environ["RUNQ_PHYSICAL_CHIP"]),
            "job": int(os.environ["RUNQ_JOB_ID"]),
            "host": socket.gethostname(),
            "allocation": alloc["name"],
        }
        publish(arrivals / f"{rank}.json", receipt)
        if not wait_for(
            [arrivals / f"{i}.json" for i in range(world)],
            min(args.deadline_unix, time.time() + 240),
            stopped=stop_before_training,
        ):
            return
        peers = [read(arrivals / f"{i}.json") for i in range(world)]
        require(
            {r["rank"] for r in peers} == set(range(world))
            and len({r["chip"] for r in peers}) == world
            and len({r["job"] for r in peers}) == world
            and all(r["host"] == receipt["host"] and r["allocation"] == receipt["allocation"] for r in peers),
            "local rank group needs distinct physical chips on this instance",
        )
        failed = group / "prepare-failed.json"
        if rank == 0:
            try:
                publish(group / "prepared.json", prepare_generation(run, release, objects, job, rows, g))
            except Exception as error:
                publish(failed, {"error": str(error)})
                raise
        if not wait_for(
            [group / "prepared.json"], args.deadline_unix, stopped=stop_before_training, failed=failed
        ):
            return
        if stop_before_training():
            return
        setup = read(group / "prepared.json")
        sys.argv = [
            str(segmented.__file__),
            setup["area"],
            setup["execution_plan"],
            job["case"],
            str(rank),
            str(g),
            "--until",
            str(job["target_tokens"]),
        ]
        segmented.main(deadline=math.inf, window=window)
        if window.paused:
            return
        publish(group / f"finished-{rank}.json", receipt)
        if rank == 0:
            wait_for(
                [group / f"finished-{i}.json" for i in range(world)],
                min(time.time() + 240, args.deadline_unix + 60),
            )
            complete(run, release, job, setup, g)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    ops = parser.add_subparsers(dest="op", required=True)
    rank = ops.add_parser("rank", help="运行已冻结、本机目标镜像里的单个开发 rank")
    for key in ("manifest", "release", "objects", "work-dir"):
        rank.add_argument("--" + key, type=Path, required=True)
    rank.add_argument("--task", required=True)
    rank.add_argument("--generation", type=int, required=True)
    rank.add_argument("--deadline-unix", type=float, default=math.inf)
    run_rank(parser.parse_args())


if __name__ == "__main__":
    main()
