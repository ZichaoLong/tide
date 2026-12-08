"""Resource-aware frontend to the frozen, allocation-private runq."""

from collections import Counter
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import shutil
import sys
import threading
import time

from .assets import read, sha
from .dispatch import (
    AccountQueue,
    chip_profiles,
    cpu_backfill,
    cpu_opening,
    group_profile,
    local_group_opening,
    missing_inputs,
    offer,
    retire_workspace,
    session_directory,
    smi_driver,
    smi_models,
    submission,
    target_offer,
)
from .policy import CPU, NPU
from .target_placement import GroupGuards, QUEUE_GRACE_SECONDS, RETURN_REASON
from .sites import LOCAL
from .execution import Execution
from .ledger import Claim, bind, execution_receipt, key, preserve, publish
from tide_portable import require, observed_runtime
import runtime_migration3 as migration

END = {"completed", "failed", "blocked", "cancelled", "unconfirmed"}


def placement(w, report, active, *, after_drain=False):
    cap = report["capacity"]
    threads = sum(x["work"]["world"] * x["work"]["threads"] for x in active)
    ram = sum(x["work"]["world"] * x["work"]["ram_mib"] * 2**20 for x in active)
    headroom = cap.get("memory_headroom")
    meminfo = {
        v.split(":")[0]: int(v.split()[1]) * 1024
        for v in Path("/proc/meminfo").read_text().splitlines()
        if v.startswith(("MemTotal:", "MemAvailable:"))
    }
    available = min(meminfo["MemAvailable"], headroom if headroom is not None else meminfo["MemAvailable"])
    if after_drain:
        available += ram
        threads = ram = 0
    available = min(available, (cap.get("memory_limit") or meminfo["MemTotal"]) - ram)
    if threads + w["threads"] * w["world"] > cap["threads"] or w["ram_mib"] * 2**20 * w["world"] > available:
        return None
    if w["backend"] == "cpu":
        return ["cpu"]
    used = Counter(board for x in active for board in x["boards"])
    options = []
    for board, card in report["cards"].items():
        chips = [v for v in card["chips"].values() if v["health"] == "OK"]
        free = sorted(
            (v["total"] - v["used"] for v in chips if v["total"] - v["used"] >= w["hbm_mib"] * 2**20),
            reverse=True,
        )
        if after_drain:
            # At most our own chip count can turn an under-sized free slot into a fit.
            held_sizes = [v["total"] for v in chips
                          if v["total"] >= w["hbm_mib"] * 2**20 > v["total"] - v["used"]]
            free.extend(sorted(held_sizes, reverse=True)[:used[board]])
        else:
            free = free[:max(0, len(chips) - used[board])]
        for size in free:
            options.append((size, board))
    options.sort(reverse=True)
    return [b for _, b in options[: w["world"]]] if len(options) >= w["world"] else None


def can_wait_for_claim(ledger, name):
    _, previous, owner = ledger.inspect(name)
    if previous and previous["status"] in ("completed", "blocked"):
        return False
    return not owner or (
        owner["owner"] != ledger.owner and (ledger.static or ledger.expired(owner["owner"]))
    )


def next_work(ready, report, active, ledger, recover):
    for w in ready:
        name = w["name"]
        if name in active:
            continue
        boards = placement(w, report, active.values())
        if boards:
            got = ledger.acquire(name, recover)
            if got:
                claim, previous = got
                return w, boards, claim, previous
        elif w["world"] > 1 and active and placement(w, report, active.values(), after_drain=True):
            if can_wait_for_claim(ledger, name):
                # Leave local slots open for this group. A newly arrived free instance can still claim it.
                return None
    return None


class Queue:
    def __init__(self, release, local, env, log):
        self.release = release
        self.shared = local / "cluster" / "private"
        self.root = local / "wal"
        self.env = {
            **os.environ,
            **env,
            "RUNQ_EXECUTOR": "container",
            "RUNQ_HOME": str(self.root),
            "PYTHONDONTWRITEBYTECODE": "1",
        }
        self.public_admission = (release/"tools/runq/runqlib/admission.py").is_file()
        self.startup_time = time.monotonic()
        self.resource_protocol = 1
        self.capabilities = ()
        self.next_sample = 0.0
        self.observed_cards = {}
        self.chip_models = {}
        self.driver_version = None
        self.next_model_query = 0.0
        self.runq_status = {}
        self.cmd = [sys.executable, "-B", "-I", str(release / "tools/runq/launcher.py"),
                    "--root", str(self.root), "--json", "cluster"]
        self.env["RUNQ_PYTHON"] = sys.executable
        self.server = subprocess.Popen(
            [
                *self.cmd,
                "serve",
                "--shared",
                str(self.shared),
                "--worker",
                "0",
                "--workers",
                "1",
            ],
            env=self.env,
            stdout=log,
            stderr=subprocess.STDOUT,
        )

    def call(self, op, *args):
        p = subprocess.run(
            [*self.cmd, op, "--shared", str(self.shared), *args],
            env=self.env,
            capture_output=True,
            text=True,
            timeout=60,
        )
        if p.returncode:
            raise RuntimeError("runq " + op + ": " + (p.stderr + p.stdout)[-2000:])

    def report(self):
        if self.server.poll() is not None:
            raise RuntimeError("private runq exited; see session log")
        p = self.shared / ".runq-cluster/workers/0.json"
        if not p.exists():
            return None
        r = read(p)
        self.resource_protocol = r.get("resource_protocol", 1)
        self.capabilities = r.get("capabilities", ())
        if self.public_admission and self.resource_protocol < 3:
            if time.monotonic()-self.startup_time < 60:
                return None
            raise RuntimeError("冻结运行包的节点未确认 runq 物理资源准入协议 3")
        if time.time() - r["at"] > 60:
            raise RuntimeError("private runq is unresponsive")
        # The frozen dispatcher starts its sampler only after the first NPU submission.
        # Probe the granted devices independently to admit that first job and refresh idle chips.
        masks = [self.env.get(k) for k in ("ASCEND_VISIBLE_DEVICES", "ASCEND_RT_VISIBLE_DEVICES")]
        npu = not any(m in ("", "-1") for m in masks) and any(Path("/dev").glob("davinci[0-9]*"))
        if not npu:
            raise RuntimeError("no allocated Ascend chips are visible to this NPU-only campaign")
        if time.monotonic() >= self.next_sample:
            result = subprocess.run(
                [*self.cmd[:-1], "devices"], env=self.env, capture_output=True, text=True, timeout=25
            )
            if result.returncode:
                raise RuntimeError("allocated NPU discovery failed: " + (result.stdout + result.stderr)[-1000:])
            self.observed_cards = json.loads(result.stdout)["cards"]
            if self.observed_cards.keys() - self.chip_models.keys() and time.monotonic() >= self.next_model_query:
                self.next_model_query = time.monotonic() + 300
                smi = shutil.which("npu-smi") or next((p for p in ("/usr/local/sbin/npu-smi",
                    "/usr/local/Ascend/driver/tools/npu-smi") if Path(p).is_file()), None)
                if smi:
                    try:
                        names = subprocess.run([smi, "info"], capture_output=True, text=True, timeout=7, check=True)
                        self.chip_models.update(smi_models(names.stdout))
                        self.driver_version = smi_driver(names.stdout)
                    except (OSError, subprocess.SubprocessError):
                        pass  # Unknown hardware may still execute; only identified hardware can certify an exclusion.
            status = subprocess.run(
                [*self.cmd[:-1], "status"], env=self.env, capture_output=True, text=True, timeout=25
            )
            if status.returncode:
                raise RuntimeError("private queue status failed: " + (status.stdout + status.stderr)[-1000:])
            self.runq_status = json.loads(status.stdout)
            self.next_sample = time.monotonic() + 3
        return {**r, "cards": self.observed_cards, "chip_models": self.chip_models, "runq_status": self.runq_status,
                "driver_version": self.driver_version}

    def submit(self, w, claim, commands, boards, active, folder):
        args, port = submission(self.release, w, claim, commands, active, folder, self.env, boards=boards,
                                resource_protocol=self.resource_protocol, capabilities=self.capabilities)
        try:
            self.call("submit", "--worker", "0", "--cwd", str(folder), *args)
        except Exception:
            self.call("cancel", claim.token)
            raise
        return dict(keys=[claim.token], port=port, boards=boards, work=w, claim=claim)

    def receipt(self, x):
        p = self.shared / ".runq-cluster/receipts" / (key(x["keys"][0]) + ".json")
        return read(p) if p.is_file() else {}

    def states(self, x):
        return [self.receipt(x).get("state", "queued")]

    def close(self):
        if self.server.poll() is None:
            self.server.terminate()
            try:
                self.server.wait(timeout=45)
            except subprocess.TimeoutExpired:
                self.server.kill()
                self.server.wait()


def selected_resume(engine, w, restored, path):
    if not path:
        return
    if w["kind"] == "native":
        expected = (restored or {}).get("resume") or engine.study.data["native"][w["model"]]["resume"]
        require(
            expected and sha(path) == expected["sha256"],
            "explicit checkpoint differs from the accepted predecessor",
        )
    else:
        expected = engine.segment_resume(w, restored)
        given = read(path)
        require(
            expected
            and given["plan"] == expected["plan"]
            and given["case"] == w["case"]
            and given["tokens"] == expected["tokens"]
            and given["coverage"] == expected["coverage"]
            and [r["sha256"] for r in given["ranks"]] == [r["sha256"] for r in expected["ranks"]],
            "explicit rank manifest differs from the accepted predecessor",
        )
        for r in given["ranks"]:
            source = path.parent / r["path"]
            if source.is_file():
                preserve(engine.checkpoints / "objects", source, r["sha256"], static=engine.static)
            else:
                require(sha(engine.blob(r["sha256"])) == r["sha256"], "explicit rank file is missing")


def fail_attempt(engine, ledger, claim, previous, failures, error, *, disposition="failure", capacity=None,
                 remeasure_after=None, target_hbm=None):
    reason = str(error)
    try:
        recovery = engine.recovery(claim) or previous
    except (OSError, KeyError, ValueError, TypeError) as snapshot_error:
        recovery = previous
        reason += f" (checkpoint: {snapshot_error})"
    if hasattr(engine, "folder"):
        marker = engine.folder(claim) / "local-anchor.json"
        if marker.is_file():
            anchor = read(marker)
            if ((recovery or {}).get("record") or {}).get("tokens", 0) <= anchor["tokens"]:
                name = anchor["binding"] + "/" + anchor["case"]
                bind(ledger.state / "discarded-anchors" / (key(name) + ".json"), anchor, not ledger.static)
                recovery = None
                reason += " (next attempt resumes from the target screening checkpoint)"
    if remeasure_after is not None and ((recovery or {}).get("record") or {}).get("tokens", 0) > remeasure_after:
        # A usable checkpoint from this attempt still exists for diagnostics. Its contaminated
        # timed suffix cannot be combined with a fresh hardware or contention-free measurement.
        recovery = previous if ((previous or {}).get("record") or {}).get("tokens", 0) <= remeasure_after else None
        try:
            recovery = engine.recovery(claim, through=remeasure_after) or recovery
        except (OSError, KeyError, ValueError, TypeError) as snapshot_error:
            reason += f" (earlier checkpoint: {snapshot_error})"
        reason += " (repeating the timed calibration interval)"
    reviews = None
    status = "retry"
    if disposition == "capacity_review":
        reviews = ledger.capacity_reviews.get(claim.task, 0) + 1
        if reviews >= 2:
            status = "blocked"
    elif disposition in ("temporary", "contention"):
        status = "released"
    elif disposition in ("failure", "timing_review"):
        failures += 1
        if failures >= 2:
            status = "blocked"
    ledger.decide(claim, status, reason=reason, recovery=recovery, failures=failures, capacity_oom=capacity,
                  capacity_review_count=reviews, target_hbm=target_hbm, hbm_retry_exclusive=disposition == "shared_oom")
    print(f"{claim.task} generation {claim.generation}: {reason}", file=sys.stderr, flush=True)


def classify_failure(engine, work, claim, receipt, release, error):
    """Only a certified development alternative may be removed from a paired comparison."""
    from .capacity import has_target_oom, target_oom

    case = work.get("case", "")
    shared = work.get("target_memory") and work["chip_mode"] == "shared"
    if work.get("backend") != "npu" or not (shared or case.startswith(("s0-g", "s1-g"))):
        return "failure", error, None
    samples = receipt.get("rank_observations") or []
    external = any(r.get("external_seen") or r.get("max_queue_peers") for r in samples)
    folder = engine.folder(claim)
    try:
        worker = (work['binding'], case, claim.generation) if work.get('k1_probe') else None
        oom = has_target_oom(folder, work["world"], worker=worker)
    except (OSError,ValueError) as log_error:
        return "failure", f"{error} (rank log unavailable: {log_error})", None
    if work.get('k1_probe') and oom and not external and receipt.get('state') == 'failed':
        from .capacity import build_target_oom
        try:
            raw = build_target_oom(work, claim, folder, receipt, group_profile(folder, receipt['placements']),
                                   release, read_worker=True)
        except (ValueError, KeyError, TypeError, OSError) as exc:
            return 'contention', f'K1 probe OOM needs a clean placement measurement: {exc}', None
        else:
            return 'capacity_oom', 'exclusive NPU capacity exhausted on this hardware', raw
    if shared:
        if oom:
            return "shared_oom", "shared NPU allocation OOM; repeat on an exclusive chip", None
        return "failure", error, None
    if work.get('k1_probe') and ('probe measurements' in str(error) or 'missing placement samples' in str(error)):
        return 'contention', error, None
    if not oom:
        if "calibration timing has interference or missing placement samples" in str(error):
            return "contention" if external else "timing_review", error, None
        if receipt.get("state") in ("cancelled", "unconfirmed"):
            return "temporary", f"interrupted calibration: {error}", None
        return "failure", error, None
    if external:
        return "contention", "NPU OOM with observed external or co-resident use", None
    if work.get("site") == LOCAL:
        return "capacity_review", "local NPU OOM; inspect this placement before retrying", None
    try:
        spec = engine.study.spec(work["binding"])
        row = spec["cases"][case]
        if (row["batch"], row["ranks"]) in map(tuple, spec["candidates"]):
            profile = group_profile(folder, receipt.get("placements") or [])
            proof = target_oom(work, claim, folder, receipt, profile, release)
            if proof:
                return "capacity_oom", "exclusive NPU capacity exhausted on this hardware", proof
    except (OSError, ValueError, TypeError, KeyError) as evidence_error:
        return "capacity_review", f"NPU OOM with incomplete placement evidence: {evidence_error}", None
    return "capacity_review", "NPU OOM requiring capacity evidence review on this placement", None


def adopt_account_generation(study, engine, queue, work, checkpoints):
    _, prev, owner = study.ledger.inspect(work["name"])
    if not owner or owner["owner"] == study.ledger.owner:
        return False
    old = Claim(**owner)
    rec = queue.record(old.token)
    if not rec:
        return False
    # The per-site controller lock excludes the preceding client. The exact
    # generation key and an independent terminal queue receipt fence its worker.
    if rec["state"] not in END:
        return True
    folder = engine.folder(old)
    try:
        require(rec["state"] == "completed", "account job ended " + rec["state"])
        spec = read(folder / "task.json")
        require(spec["name"] == old.task and spec.get("site") == CPU, "different account attempt")
        product = engine.product(spec, old)
        details = queue.call("show", old.token)
        product["execution"] = {
            k: spec.get(k)
            for k in (
                "site",
                "threads",
                "thread_source",
                "chip_mode",
                "share_width",
                "policy_revision",
                "ownership_epoch",
            )
        }
        product["execution"]["runq"] = {
            k: details.get(k) for k in ("id", "state", "usage", "started", "finished")
        }
        publish(folder / "runq-receipt.json", details, replace=True)
        study.ledger.decide(old, "completed", product=product)
    except (ValueError, TypeError, KeyError, OSError) as exc:
        previous = prev or {}
        fail_attempt(engine, study.ledger, old, previous.get("recovery"), previous.get("failures", 0), exc)
    retire_workspace(checkpoints, old.owner, study)
    return True


def finish_retirements(study, selected, observing, stopping):
    """Before natural exit, distinguish an abandoned owner from one still renewing its lease."""
    deadline = time.monotonic() + study.ledger.lease
    while observing:
        remaining = max(0, deadline - time.monotonic())
        if stopping.wait(min(5, remaining)):
            return
        _, refreshed = study.retire_frozen_calibrations(selected)
        observing = {o: seq for o, seq in observing.items() if o in refreshed and refreshed[o] == seq}
        if remaining <= 5:
            return


def serve(args, study, objects, checkpoints, manifest, assigned, *, programs=None, runtime_receipt=None):
    programs = programs or study.release
    ledger = study.ledger
    memory = getattr(ledger, "target_memory", None)
    if memory:
        from .hbm import instance_memory, sample
        from .probe_wait import ProbeIntervals
        from itertools import chain
    role = getattr(args, "role", NPU)
    policy = getattr(study, "execution_policy", None)
    runtime = observed_runtime()
    require(
        runtime == (migration.SOURCE if role == CPU else migration.TARGET),
        "站点运行栈与冻结版本不符 " + str(runtime),
    )
    if role == NPU and runtime_receipt and runtime_receipt.get("target_910b_ops"):
        from .operators import target_image
        image = target_image()
    else:
        image = dict(image_digest_source="frozen_release", image=migration.EFS_IMAGE if role != CPU else None,
                     image_digest=migration.IMAGE_DIGEST if role != CPU else None)
    os.environ["TIDE_EFS_STATIC"] = str(int(ledger.static))
    stopping = threading.Event()
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: stopping.set())
    beat_stop = threading.Event()

    def beat():
        while not beat_stop.is_set():
            try:
                ledger.heartbeat()
            except OSError as exc:
                print("heartbeat:", str(exc), file=sys.stderr, flush=True)
                stopping.set()
                break
            beat_stop.wait(10)

    heartbeat = threading.Thread(target=beat, daemon=True)
    heartbeat.start()
    active = {}
    logdir = study.results / "sessions" / ledger.owner
    logdir.mkdir(parents=True, exist_ok=True)
    probe_intervals = ProbeIntervals(logdir) if memory else None
    last_sample = {}
    observed_chips = {}
    instance = (None, [])

    def site_placement(work, *, after_claim=False):
        if role != NPU:
            return work, None
        if memory:
            work = memory.plan(work, instance)
        return study.capacity_placement(work, observed_chips, after_claim=after_claim)

    exit_reason = "stopped"
    try:
        if policy:
            for h, v in read(study.release / "objects.json").items():
                if "data" in v["roles"] and (
                    not (objects / h).is_file() or (objects / h).stat().st_size != v["size"]
                ):
                    raise ValueError(f"{role} is missing frozen input {h}, see --inputs")
        with (
            session_directory(role, checkpoints, ledger.owner) as local,
            (logdir / "runq.log").open("ab") as log,
        ):
            tmp = str(local)
            platform = os.environ.get("MA_JOB_ID") or os.environ.get("BATCH_JOB_ID") or socket.gethostname()
            site = role if role == CPU else args.site
            alloc = dict(
                kind="efs",
                name=f"{platform}-{ledger.owner}",
                host=socket.gethostname(),
                site=site,
                **image,
                backend=role,
                runtime=runtime,
                release=manifest["release"],
            )
            if runtime_receipt is not None:
                alloc["device_runtime"] = runtime_receipt
            bind(local / "allocation.json", alloc)
            env = {
                "MAFLOW_RUN": alloc["name"],
                "MAFLOW_WORK": tmp,
                "TIDE_EFS_ALLOCATION": str(local / "allocation.json"),
                "TIDE_EFS_STATIC": str(int(ledger.static)),
            }
            bind(logdir / "allocation.json", alloc, not ledger.static)
            engine = Execution(study, objects, checkpoints, local / "cache", programs, allocation=alloc)
            queue_class = AccountQueue if role == CPU else Queue
            q = queue_class(programs, local, env, log)
            waits = {}
            retry_after = {}
            share_waits = {}
            guards = GroupGuards(ledger.state, ledger.owner)
            last_work = time.monotonic()
            next_frontier = 0.0
            next_status = 0.0
            candidates = []
            retiring_calibrations = set()
            observing_retirements = {}
            try:
                while not stopping.is_set():
                    report = q.report()
                    if not report:
                        if probe_intervals:
                            probe_intervals.observe(None)
                        stopping.wait(0.5)
                        continue
                    updated_chips = chip_profiles(report["cards"], report.get("chip_models", {}), alloc, observed_chips,
                                                  driver_version=report.get("driver_version")) if policy and role != CPU else {}
                    if time.monotonic() >= next_status or updated_chips != observed_chips:
                        observed_chips = updated_chips
                        if memory:
                            instance = instance_memory(observed_chips)
                        chips = [chip for board in report["cards"].values() if board.get("health", "OK") == "OK"
                                 for chip in board["chips"].values() if chip["health"] == "OK"]
                        last_sample = dict(healthy_chips=len(chips), threads=report["capacity"]["threads"],
                                           memory_headroom=report["capacity"].get("memory_headroom"),
                                           free_hbm_bytes_per_chip=sorted(v["total"] - v["used"] for v in chips),
                                           chip_profiles=list(observed_chips.values()))
                        trial = getattr(study, 'trial', None)
                        if trial and trial.revised and trial.probe in policy.rows:
                            probe = dict(name=trial.probe, model=trial.spec['model'], binding=trial.binding, kind='segment',
                                         case='s0-g32r4', limit=study.spec(trial.binding)['cases']['s0-g32r4']['milestones'][0], backend='npu', world=4)
                            requested = policy.work_settings(probe, role, 1, study)
                            shape = memory.plan({**probe, **requested}, instance)
                            limits = policy.site_config(role)
                            _, why = offer(shape, report, active, limits)
                            last_sample['k1_eligible'] = (limits.get('worker_limit') != 0 and why not in
                                ('instance_chip_count','instance_chip_health_or_hbm','site_thread_capacity','site_ram_capacity'))
                            last_sample['k1_free_chips'] = [observed_chips[f'{board}/{physical}']
                                for board, data in report['cards'].items() for physical, chip in data['chips'].items()
                                if data.get('process_table_observed') and chip.get('processes') == []
                                and f'{board}/{physical}' in observed_chips]
                        if memory:
                            last_sample["probe_wait_sampling"] = True
                        if getattr(policy, "placement", None):
                            last_sample["target_placement"] = policy.placement
                        publish(logdir / "status.json", dict(state="running", at=time.time(), **last_sample), replace=True)
                        next_status = time.monotonic() + 60
                    completed = []
                    for name, x in active.items():
                        w, c = x["work"], x["claim"]
                        states = q.states(x)
                        x["queue_state"] = states[0]
                        if hasattr(q, "receipt"):
                            receipt = q.receipt(x)
                            if receipt and receipt != x.get("receipt"):
                                x["receipt"] = receipt
                                publish(engine.folder(c)/"runq-receipt.json",receipt,replace=True)
                                if memory and receipt.get("state") == "running":
                                    memory.publish_overrun(ledger, w, sample(w, c, receipt, observed_chips))
                        if (ledger.files(name, c.generation) / "decision.json").is_file():
                            for k, st in zip(x["keys"], states):
                                if st not in END:
                                    q.call("cancel", k)
                            completed.append(name)
                            continue
                        receipt = x.get("receipt", {})
                        if c.token in retiring_calibrations:
                            queue_state = receipt.get("state") if receipt.get("key") == c.token else None
                            if queue_state in END - {"completed"}:
                                ledger.decide(c, "released", reason="formal_recipe_frozen",
                                              recovery=x["recovery"], failures=x["failures"])
                                completed.append(name)
                                continue
                            if queue_state != "completed":
                                if not x.get("cancel_requested") and time.monotonic() >= x.get("next_cancel_attempt", 0):
                                    try:
                                        q.call("cancel", c.token)
                                        x["cancel_requested"] = True
                                    except (OSError, RuntimeError, subprocess.TimeoutExpired) as exc:
                                        print(f"retrying calibration cancellation {c.token}: {exc}", file=sys.stderr, flush=True)
                                        x["next_cancel_attempt"] = time.monotonic() + 10
                                continue
                        if (w.get("claim_mode") == "ready" and receipt.get("key") == c.token
                                and receipt.get("state") == "cancelled" and receipt.get("reason") in (RETURN_REASON, "admission_expired_before_launch")):
                            # runq returned the group before launching any rank. Keep the incoming
                            # recovery and failure count; give another instance the next claim.
                            ledger.decide(c, "released", reason=receipt["reason"], recovery=x["recovery"], failures=x["failures"])
                            retry_after[name] = time.monotonic() + QUEUE_GRACE_SECONDS
                            completed.append(name)
                            continue
                        if any(v in END - {"completed"} for v in states):
                            for k, st in zip(x["keys"], states):
                                if st not in END:
                                    q.call("cancel", k)
                        if not all(s in END for s in states):
                            continue
                        try:
                            require(all(s == "completed" for s in states), "runq rank state " + str(states))
                            product = engine.product(w, c)
                            if policy:
                                receipt = x.get("receipt", {})
                                product["execution"] = execution_receipt(w, receipt)
                                if memory:
                                    measurement = sample(w, c, receipt, observed_chips, folder=engine.folder(c), product=product)
                                    if measurement:
                                        product["execution"]["target_hbm"] = measurement
                                if w.get("case", "").startswith(("s0-g", "s1-g")):
                                    samples = receipt.get("rank_observations", [])
                                    if {r["rank"] for r in samples} != set(range(w["world"])) or any(
                                        r["external_seen"]
                                        or r["max_queue_peers"]
                                        or r["samples"] <= r["missing_process_samples"]
                                        for r in samples
                                    ):
                                        raise ValueError("calibration timing has interference or missing placement samples")
                                    product["execution"]["capacity_profile"] = group_profile(
                                        engine.folder(c), receipt.get("placements") or [])
                            if w.get('k1_probe'):
                                from .k1_trial import verify_probe
                                verify_probe(product, c, study.trial.spec)
                            if ledger.decide(c, "completed", product=product):
                                bind(
                                    (study.trial.accepted_dir(name) if getattr(study,"trial",None) else study.results) / "accepted" / (key(name) + ".json"),
                                    dict(task=name, generation=c.generation, product=product),
                                    not ledger.static,
                                )
                        except (OSError, ValueError, KeyError, TypeError) as exc:
                            disposition, reason, cap = (classify_failure(engine, w, c, x.get("receipt", {}),
                                manifest["release"], exc) if policy else ("failure", exc, None))
                            remeasure = w["limit"] - 131072 if disposition in (
                                "capacity_oom", "capacity_review", "contention", "timing_review") else None
                            measurement = (sample(w, c, x.get("receipt", {}), observed_chips, folder=engine.folder(c),
                                                  shared_oom=disposition == "shared_oom") if memory else None)
                            fail_attempt(engine, ledger, c, x["recovery"], x["failures"], reason,
                                         disposition=disposition, capacity=cap, remeasure_after=remeasure,
                                         target_hbm=measurement)
                        completed.append(name)
                    for n in completed:
                        del active[n]
                    selected = {study.task_model(args.task)} if args.task else assigned
                    if assigned is not None and selected is not None:
                        selected = assigned & selected
                    if completed or time.monotonic() >= next_frontier:
                        candidates = study.ready(selected, include_capacity_waits=True) if memory else study.ready(selected)
                        if policy and role == NPU and getattr(study.exchange, "site", None) == NPU:
                            retiring_calibrations, observing_retirements = study.retire_frozen_calibrations(selected)
                        if policy:
                            policy.refresh_evidence(study)
                            candidates = policy.work(candidates, role, study.strategy(), study)
                            for rank, w in enumerate(candidates):
                                w["dispatch_priority"] = 100000 - rank
                            waits = {}
                            candidates_present = []
                            for w in candidates:
                                missing = missing_inputs(study, w, objects, checkpoints)
                                if missing:
                                    waits[w["name"]] = {"reason": "missing_input", "sha256": missing}
                                else:
                                    candidates_present.append(w)
                            candidates=candidates_present
                            names = {w["name"] for w in candidates}
                            share_waits = {n: t for n, t in share_waits.items() if n in names}
                        next_frontier = time.monotonic() + 10
                    ready = list(candidates)
                    if args.task:
                        ready = [w for w in ready if w["name"] == args.task]
                        if (args.task in study.names and study.names[args.task] in study.native) or key(
                            args.task
                        ) in study.terminal or args.task in study.blocked:
                            exit_reason = "selected_task_terminal"
                            break
                    finished = study.finish()
                    session_drain = (logdir / "drain.json").is_file()
                    draining = finished or session_drain or (ledger.state / "drain").is_file()
                    if draining and not active:
                        exit_reason = "final" if finished else "session_drained" if session_drain else "drained"
                        break
                    if draining and probe_intervals:
                        probe_intervals.observe(None)
                    if not draining:
                        if policy:
                            chosen = None
                            protected = None
                            chip_opening = None
                            deferred = []
                            possible = None
                            passes = (chain(((False, w) for w in ready), ((True, w) for w in deferred))
                                      if memory else ((False, w) for w in ready))
                            for fallback, w in passes:
                                if w["name"] in active:
                                    continue
                                if w["name"] in retry_after:
                                    if time.monotonic() < retry_after[w["name"]]:
                                        waits[w["name"]] = {"reason": "recent_admission_return"}
                                        continue
                                    del retry_after[w["name"]]
                                if role == CPU and adopt_account_generation(study, engine, q, w, checkpoints):
                                    waits[w["name"]] = {"reason": "existing_account_generation"}
                                    continue
                                original_work = w
                                w, wait_reason = site_placement(original_work)
                                if wait_reason:
                                    waits[w["name"]] = {"reason": wait_reason}
                                    continue
                                limits = policy.config["sites"][NPU if role == LOCAL else role]
                                if protected:
                                    large, opening = protected
                                    if not cpu_backfill(w, large, opening, report, active, limits):
                                        waits[w["name"]] = {
                                            "reason": "protected_cpu_start",
                                            "task": large["name"],
                                        }
                                        continue
                                ready_claim = w.get("claim_mode") == "ready"
                                if ready_claim:
                                    w, boards, why = target_offer(w, report, active, limits, chip_opening, share_waits)
                                else:
                                    boards, why = offer(w, report, active, limits)
                                if not boards:
                                    waits[w["name"]] = {"reason": why}
                                    if memory and w.get("target_memory"):
                                        waits[w["name"]].update(request_hbm_mib=w["hbm_mib"], chip_mode=w["chip_mode"],
                                                                 hbm_source=w["target_memory"]["source"])
                                    if w.get("capacity_hbm_floor_mib"):
                                        waits[w["name"]]["capacity_hbm_floor_mib"] = w["capacity_hbm_floor_mib"]
                                    if ready_claim:
                                        if chip_opening and why == "protecting_local_group":
                                            waits[w["name"]]["local_group"] = chip_opening["work"]["name"]
                                        if (chip_opening is None and w["world"] > 1 and active
                                                and why in ("waiting_for_chip_group_hbm_or_host",
                                                            "waiting_for_site_host_budget", "site_worker_limit")
                                                and not w.get("capacity_predecessor")
                                                and can_wait_for_claim(ledger, w["name"])
                                                and (not memory or memory.probe(w, ledger, independent=True))):
                                            opening = local_group_opening(w, report, active, limits)
                                            if opening:
                                                turn = guards.volunteer(w["name"], max(0, opening["when"] - time.time()))
                                                if turn is not None:
                                                    chip_opening = opening
                                                    waits[w["name"]].update(local_group_turn=turn,
                                                                            local_group_boards=sorted(opening["boards"]),
                                                                            opening_unix=opening["when"])
                                                elif guards.error:
                                                    waits[w["name"]]["group_guard_error"] = guards.error
                                        continue
                                    protect_host = (
                                        why == "waiting_for_cpu_or_ram"
                                        and w["threads"] > 1
                                        or why == "waiting_for_site_host_budget"
                                        and (w["world"] > 1 or w["chip_mode"] == "exclusive")
                                    )
                                    if protect_host and not w.get("k1_probe") and not protected and can_wait_for_claim(ledger, w["name"]):
                                        protected = (w, cpu_opening(w, report, active, limits))
                                    continue
                                if w.get('k1_probe') and why != 'ready':
                                    waits[w['name']] = {'reason':'waiting_for_four_free_chips'}
                                    continue
                                if w.get('k1_probe') and study.trial.prefer_other_host(logdir, observed_chips):
                                    waits[w['name']] = {'reason':'preferring_available_910b1'}
                                    continue
                                independent = why == "ready" and (fallback or w.get("hbm_preferred", False))
                                predecessor = w.get("capacity_predecessor")
                                if predecessor or memory and not memory.probe(w, ledger, independent=independent):
                                    guarded = bool(predecessor or w.get("capacity_watch"))
                                    reason = "waiting_for_target_hbm_probe" if guarded else "preferring_unmeasured_recipe"
                                    waits[w["name"]] = dict(reason="waiting_for_capacity_first_seed" if predecessor else reason,
                                                            model=w["model"],
                                                            preferred=w.get("hbm_preferred", False))
                                    if predecessor:
                                        waits[w["name"]]["predecessor"] = predecessor
                                    if guarded and why == "ready" and possible is None and can_wait_for_claim(ledger, w["name"]):
                                        possible = dict(task=w["name"], model=w["model"], boards=boards, host=socket.gethostname(),
                                                        reason=waits[w["name"]]["reason"])
                                    if not guarded and not fallback and why == "ready":
                                        deferred.append(original_work)
                                    continue
                                got = study.exchange.acquire(w, engine.recovery)
                                if got:
                                    c, prev = got
                                    try:
                                        if prev and (prev.get("recovery") or w.get("reviewed_generation")):
                                            settings = policy.work_settings(original_work, role, len(ready), study, prev.get("recovery"))
                                            original_work = {**original_work, **settings}
                                        checked, wait_reason = site_placement(original_work, after_claim=True)
                                        if ready_claim and not wait_reason:
                                            checked, boards, why = target_offer(checked, report, active, limits,
                                                                                chip_opening, share_waits)
                                            if not boards:
                                                wait_reason = why
                                        elif not wait_reason and any(checked.get(k) != w.get(k) for k in
                                                                  ("hbm_mib", "chip_mode", "share_width", "threads", "ram_mib", "reservation_seconds")):
                                            boards, why = offer(checked, report, active, limits)
                                            if not boards:
                                                wait_reason = why
                                            elif checked.get("k1_probe") and why != "ready":
                                                wait_reason = "waiting_for_four_free_chips"
                                        independent = why == "ready" and (fallback or checked.get("hbm_preferred", False))
                                        if not wait_reason and memory and not memory.probe(checked, ledger, c, independent=independent):
                                            wait_reason = "waiting_for_target_hbm_probe"
                                    except (OSError, KeyError, TypeError, ValueError) as error:
                                        previous = prev or {}
                                        fail_attempt(engine, ledger, c, previous.get("recovery"),
                                                     previous.get("failures", 0), error)
                                        next_frontier = 0.0
                                        continue
                                    if wait_reason:
                                        c, prev = got
                                        ledger.decide(c, "released", reason=wait_reason,
                                                      recovery=(prev or {}).get("recovery"), failures=(prev or {}).get("failures", 0))
                                        next_frontier = 0.0
                                        continue
                                    waits.pop(w["name"], None)
                                    chosen = (
                                        {**checked, "pending_start_window": why == "waiting_group"},
                                        boards,
                                        *got,
                                    )
                                    break
                            if probe_intervals:
                                probe_intervals.observe(None if chosen else possible)
                            if chip_opening is None:
                                guards.release()
                            if time.monotonic() >= getattr(q, "next_wait_report", 0):
                                publish(
                                    logdir / "waiting.json", dict(at=time.time(), items=waits), replace=True
                                )
                                q.next_wait_report = time.monotonic() + 15
                        else:
                            chosen = next_work(ready, report, active, ledger, engine.recovery)
                        if chosen:
                            w, boards, c, prev = chosen
                            name = w["name"]
                            recovery = (prev or {}).get("recovery")
                            failures = (prev or {}).get("failures", 0)
                            if args.resume_from:
                                try:
                                    selected_resume(engine, w, recovery, args.resume_from)
                                except (OSError, KeyError, ValueError) as exc:
                                    ledger.decide(c, "released", reason=str(exc), recovery=recovery, failures=failures)
                                    raise
                            try:
                                commands = engine.commands(w, c, recovery, args.resume_from)
                                x = q.submit(w, c, commands, boards, active.values(), engine.folder(c))
                                active[name] = {**x, "recovery": recovery, "failures": failures, "submitted_at":time.time()}
                            except Exception as exc:
                                fail_attempt(engine, ledger, c, recovery, failures, exc)
                                next_frontier = 0.0
                                continue
                            print(
                                json.dumps(dict(claim=name, generation=c.generation, boards=boards)), flush=True
                            )
                            last_work = time.monotonic()
                    if draining:
                        guards.release()
                    if active or (role==CPU and any(reason.get("reason")=="existing_account_generation" for reason in waits.values())):
                        last_work = time.monotonic()
                    if not active and args.idle_exit and time.monotonic() - last_work >= args.idle_exit:
                        exit_reason = "idle_no_admissible_task"
                        break
                    stopping.wait(1 if active or ready else 5)
            finally:
                guards.release()
                if probe_intervals:
                    probe_intervals.observe(None)
                q.close()
                for x in active.values():
                    if role == CPU:
                        continue
                    c = x["claim"]
                    if not (ledger.files(c.task, c.generation) / "decision.json").exists():
                        ledger.close_with_snapshot(c, "released", engine.recovery, x, "allocation stopped")
            if observing_retirements and exit_reason in ("final", "idle_no_admissible_task"):
                finish_retirements(study, selected, observing_retirements, stopping)
            if role == CPU and not active:
                retire_workspace(checkpoints,ledger.owner,study)
            if args.task and args.task in study.blocked:
                raise RuntimeError(study.blocked[args.task])
    except Exception as error:
        exit_reason = f"error: {error}"
        raise
    finally:
        beat_stop.set()
        heartbeat.join(timeout=3)
        publish(logdir / "status.json", dict(state="stopped", reason=exit_reason, at=time.time(), **last_sample), replace=True)
