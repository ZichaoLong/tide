"""One account CPU job or one allocation-local NPU group per fenced R3 attempt."""

import json
import hashlib
import re
from collections import defaultdict
from functools import lru_cache
from math import inf
import fcntl
import os
from pathlib import Path
import subprocess
import shutil
from contextlib import contextmanager
import tempfile
import sys
import time

from .assets import read
from .ledger import bind, key
from .policy import CPU, NPU
from .target_placement import PREFER_IDLE_SECONDS, QUEUE_GRACE_SECONDS

END = {"completed", "failed", "blocked", "cancelled", "unconfirmed"}


def smi_models(table):
    models = {}
    for line in table.splitlines():
        columns = line.strip().strip("|").split("|")
        words = columns[0].split()
        if len(columns) >= 3 and len(words) >= 2 and words[0].isdigit() and not words[1].isdigit():
            models[words[0]] = " ".join(words[1:])
    return models


def smi_driver(table):
    match = re.search(r"npu-smi[^\n]*?\bVersion(?:\s*:\s*|\s+)([^\s|]+)", table, re.IGNORECASE)
    return match[1] if match else None


@lru_cache(maxsize=1)
def device_stack():
    info = {}
    try:
        body = Path("/usr/local/Ascend/driver/version.info").read_bytes()
    except OSError:
        pass
    else:
        versions = dict(line.split("=", 1) for line in body.decode(errors="replace").splitlines() if "=" in line)
        info["driver"] = dict(version=versions.get("Version"), sha256=hashlib.sha256(body).hexdigest())
    settings = ("PYTORCH_NPU_ALLOC_CONF", "PYTORCH_ALLOC_CONF", "PYTORCH_NO_NPU_MEMORY_CACHING")
    allocator = {k: os.environ[k] for k in settings if os.environ.get(k)}
    if allocator:
        info["allocator"] = allocator
    return info


def hardware_class(profile):
    return {k: v for k, v in profile.items() if k != "available_mib"}


def chip_profiles(cards, models, allocation, previous=None, *, driver_version=None):
    """Keep the last clean admission size while a chip runs a job. Unknown headroom is an upper bound."""
    profiles = {}
    stack = dict(device_stack())
    if "driver" not in stack:
        # With no verifiable driver identity, an unrelated host gets its own trial.
        stack["driver"] = {"smi_version": driver_version} if driver_version else {"unobserved_host": os.uname().nodename}
    for board_id, board in cards.items():
        for physical, chip in board["chips"].items():
            if board.get("health", "OK") != "OK" or chip["health"] != "OK":
                continue
            name = str(board_id) + "/" + str(physical)
            total = chip["total"] // 2**20
            model = chip.get("chip_model") or board.get("chip_model") or models.get(str(board_id))
            hardware = dict(chip_model=model, total_mib=total, runtime=allocation["runtime"],
                            image_digest=allocation["image_digest"], **stack)
            clean = bool(board.get("process_table_observed")) and chip.get("processes") == []
            if clean:
                # Use whole GiB classes; small driver fluctuations do not open a new experiment.
                available = (chip["total"] - chip["used"]) // 2**30 * 1024
            else:
                last = (previous or {}).get(name)
                available = last["available_mib"] if last and hardware_class(last) == hardware else total
            profiles[name] = dict(hardware, available_mib=available)
    return profiles


def rank_capacity_observation(area, rank):
    """Observe the actual rank's clean chip before torch starts its computation."""
    folder = area.parents[1]
    plan = folder / "task.json"
    if not plan.is_file() or os.environ.get("RUNQ_DEVICE") != "npu:0":
        return
    work = read(plan)
    if not work.get("case", "").startswith(("s0-g", "s1-g")):
        return
    try:
        # This is the same signed runq installation that dispatched the rank.
        tools = Path(__file__).resolve().parents[1] / "tools/runq"
        sys.path.insert(0, str(tools))
        try:
            from runqlib.cloud_devices import mapping, sample, smi
        finally:
            sys.path.remove(str(tools))
        table, devices = smi(), mapping(smi("-m"))
        cards = sample(table, devices)["cards"]
        alloc = read(os.environ["TIDE_EFS_ALLOCATION"])
        physical = int(os.environ["RUNQ_PHYSICAL_CHIP"])
        profiles = chip_profiles(cards, smi_models(table), alloc, driver_version=smi_driver(table))
        for board, card in cards.items():
            chip = card["chips"].get(str(physical))
            profile = profiles.get(str(board) + "/" + str(physical))
            if (chip and card["process_table_observed"] and chip["processes"] == [] and profile
                    and profile["chip_model"] and profile["available_mib"] > 0):
                bind(folder / f"capacity-rank-{rank}.json",
                     dict(rank=rank, card=int(board), physical=physical, profile=profile),
                     os.environ.get("TIDE_EFS_STATIC") != "1")
                return
    except (ImportError, OSError, ValueError, KeyError, subprocess.SubprocessError) as err:
        print(f"capacity admission sample unavailable for rank {rank}: {err}", file=sys.stderr, flush=True)


def group_profile(folder, placements):
    """Bind the observed lower capacity of this group to the actual ordered runq placements."""
    group = []
    for rank, place in enumerate(placements):
        path = folder / f"capacity-rank-{rank}.json"
        if not path.is_file():
            return None
        sample = read(path)
        if (sample["rank"], sample["card"], sample["physical"]) != (rank, int(place["card"]), int(place["physical"])):
            return None
        group.append(sample["profile"])
    if not group or any(hardware_class(p) != hardware_class(group[0]) for p in group):
        return None
    return {**group[0], "available_mib": min(p["available_mib"] for p in group)}


def duration(work):
    return work.get("reservation_seconds", work["estimated_seconds"])


def rank_command(folder):
    folder = Path(folder)
    commands = read(folder / "commands.json")
    rank = int(os.environ.get("RUNQ_RANK", 0))
    if (
        len(commands) != int(os.environ.get("RUNQ_WORLD_SIZE", 1))
        or not 0 <= rank < len(commands)
        or not commands[rank]
    ):
        raise ValueError("runq group does not match the owned commands")
    # Keep one log per rank across a restart. No shell is involved in argument handling.
    with (folder / f"rank-{rank}.log").open("ab", buffering=0) as f:
        os.dup2(f.fileno(), 1)
        os.dup2(f.fileno(), 2)
    os.execv(commands[rank][0], commands[rank])


def submission(release, w, claim, commands, active, folder, env, *, boards=(), resource_protocol=1, capabilities=()):
    if len(commands) != w["world"]:
        raise ValueError("incorrect group size")
    bind(folder / "commands.json", commands, env.get("TIDE_EFS_STATIC") != "1")
    role = w.get("site", NPU)
    occupied = {x["port"] for x in active}
    port = next(i for i in range(4000, 64000, 64) if i not in occupied)
    args = [
        "--key",
        claim.token,
        "--backend",
        w["backend"],
        "--threads",
        str(w["threads"]),
        "--ram-mib",
        str(w["ram_mib"]),
        "--priority",
        str(int(w.get("dispatch_priority", -w["order"]))),
        "--estimated-seconds",
        str(duration(w)),
    ]
    variables = {k: env[k] for k in ("MAFLOW_WORK", "MAFLOW_RUN", "TIDE_EFS_ALLOCATION", "TIDE_EFS_STATIC")}
    variables.update(
        TIDE_R3_SITE=role,
        OMP_NUM_THREADS=str(w["threads"]),
        MKL_NUM_THREADS=str(w["threads"]),
        OPENBLAS_NUM_THREADS="1",
        TIDE_R3_THREAD_TRANSITION=str(int(w.get("allow_thread_change", False))),
    )
    if role == CPU:
        variables.update(
            TORCH_DEVICE_BACKEND_AUTOLOAD="0", ASCEND_RT_VISIBLE_DEVICES="-1", ASCEND_VISIBLE_DEVICES=""
        )
    else:
        if w.get("target_memory"):
            variables["TIDE_R3_TARGET_HBM"] = "1"
        args.extend(
            [
                "--chips",
                str(w["world"]),
                "--chip-mode",
                w["chip_mode"],
                "--max-chip-workers",
                str(w["share_width"]),
                "--hbm-mib",
                str(w["hbm_mib"]),
            ]
        )
        if w.get("claim_mode") == "ready":
            if len(boards) != w["world"]:
                raise ValueError("ready admission requires the offered physical chip group")
            if resource_protocol >= 3:
                needed = {"physical_slots","rank_order","queue_seconds","start_empty","observed_process_table"}
                if not needed <= set(capabilities):
                    raise ValueError("队列缺少目标站准入能力 " + str(sorted(needed-set(capabilities))))
                slots = [[int(p["card"]),int(p["physical"])] for p in boards]
                if role == "local-npu":
                    slots.sort(key=lambda slot: slot[1])
                rule = dict(slots=slots,rank_order="slots",queue_seconds=QUEUE_GRACE_SECONDS,
                            start_empty=w.get("start_empty",False),
                            observed_process_table=w["chip_mode"] == "exclusive" or w.get("start_empty",False))
                args.extend(["--admission", json.dumps(rule)])
            else:
                args.extend(["--metadata", json.dumps(dict(tide_claim="ready", slots=boards,
                                                           start_empty=w.get("start_empty",False)))])
        elif w["chip_mode"] == "exclusive" or w["world"] > 1:
            args.append("--reserve-chip")
            if role == "local-npu" and resource_protocol >= 3 and w["world"] > 1:
                if "rank_order" not in capabilities:
                    raise ValueError("队列未报告本机多 rank 的物理排序能力")
                args.extend(["--admission",json.dumps(dict(rank_order="physical"))])
        if w["world"] > 1:
            variables.update(
                HCCL_NPU_SOCKET_PORT_RANGE=f"{port}-{port + 23}",
                HCCL_HOST_SOCKET_PORT_RANGE=f"{port + 24}-{port + 47}",
            )
    for key, value in variables.items():
        args.extend(["--env", key + "=" + value])
    args.extend(["--", sys.executable, "-B", str(release / "job.py"), "_group", str(folder)])
    return args, port


class AccountQueue:
    def __init__(self, release, local, env, log):
        self.release, self.env = release, env
        self.last = 0
        self.snapshot = {}
        self.session = Path(local)
        self.final = {}

    def record(self, key):
        return getattr(self, "by_key", {}).get(key)

    def call(self, op, *args, cwd=None):
        p = subprocess.run(["runq", "--json", op, *args], capture_output=True, text=True, timeout=60, cwd=cwd)
        if p.returncode:
            raise RuntimeError(f"account runq {op}: " + (p.stdout + p.stderr)[-1500:])
        return json.loads(p.stdout)

    def report(self):
        if time.monotonic() >= self.last:
            self.snapshot = self.call("status")
            self.by_key = {r["job_key"]: r for r in self.snapshot["jobs"]}
            self.last = time.monotonic() + 3
        s = self.snapshot
        limits = s["limits"]
        threads = min(limits["threads"], len(os.sched_getaffinity(0)))
        free_ram = s["available_ram_bytes"]
        ram_budget = min(os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE"), limits["ram"] or inf)
        if limits["ram"] is not None:
            free_ram = min(free_ram, limits["ram"] - s["committed_ram_bytes"])
        # Only account workers from other sessions of this same run consume its site cap.
        peers = {d.name for d in self.session.parent.iterdir() if d.is_dir() and d != self.session}
        prior = []
        for row in s["jobs"]:
            match = re.fullmatch(r"[0-9a-f]{64}-g[1-9][0-9]*-([0-9a-f]{32})", row["job_key"])
            if (
                match
                and match[1] in peers
                and row["state"] not in END
                and row["backend"] in (None, "cpu")
                and "cpu" in row["request"]["threads"]
            ):
                prior.append(row)
        cap = dict(
            threads=threads,
            thread_budget=threads,
            available_threads=s["available_threads"],
            ram_budget=ram_budget,
            available_ram_bytes=max(0, free_ram),
            memory_headroom=max(0, free_ram),
            prior_threads=sum(r["request"]["threads"]["cpu"] for r in prior),
            prior_ram=sum(r["request"]["ram"]["cpu"] for r in prior),
            prior_workers=len(prior),
            prior_jobs=prior,
        )
        if limits["cpu"] is not None:
            granted = sum(
                j["backend"] == "cpu" and j["state"] in GRANTED and j["target"] == "auto" for j in s["jobs"]
            )
            cap["free_cpu_workers"] = max(0, limits["cpu"] - granted)
        return dict(capacity=cap, cards={}, account=True, runq_status=s)

    def submit(self, w, claim, commands, boards, active, folder):
        args, port = submission(self.release, w, claim, commands, active, folder, self.env)
        try:
            self.call("submit", *args, cwd=folder)
        except subprocess.TimeoutExpired as original:
            # Only a lost acknowledgement is ambiguous. Preserve a genuine submit error.
            try:
                rec = self.call("show", claim.token)
            except RuntimeError:
                raise original
            if rec["job_key"] != claim.token:
                raise original
        self.last = 0
        return dict(keys=[claim.token], port=port, boards=boards, work=w, claim=claim)

    def receipt(self, x):
        token = x["keys"][0]
        row = getattr(self, "by_key", {}).get(token, {})
        if row.get("state") in END:
            if token not in self.final:
                self.final[token] = self.call("show", token)
            return self.final[token]
        return row

    def states(self, x):
        return [self.receipt(x).get("state", "queued")]

    def close(self):
        pass


MIB = 2**20
GRANTED = {"reserved", "starting", "running"}


def _state(item):
    return item.get("queue_state", item.get("receipt", {}).get("state", "queued"))


def _waiting(item):
    return item["work"].get("pending_start_window", False) and _state(item) == "queued"


def _finish(row, now):
    req = row.get("request", {})
    end = req.get("estimated_finish_unix")
    assigned = row.get("assigned") or row.get("started")
    if end is None and assigned and req.get("estimated_seconds"):
        end = assigned + req["estimated_seconds"]
    return end if end is not None and end > now else inf


def _host(report, active, limits, when=None):
    cap = report["capacity"]
    state = report.get("runq_status", {})
    max_t = min(cap["threads"], cap.get("thread_budget", inf), limits.get("thread_budget") or inf)
    max_r = min(
        cap.get("ram_budget") or inf, cap.get("memory_limit") or inf, (limits.get("ram_mib") or inf) * MIB
    )
    free_t = min(state.get("available_threads", inf), cap.get("available_threads", max_t))
    free_r = cap.get("available_ram_bytes", cap.get("memory_headroom"))
    if free_r is None:
        free_r = state.get("available_ram_bytes")
    if free_r is None:
        free_r = next(
            int(line.split()[1]) * 1024
            for line in Path("/proc/meminfo").read_text().splitlines()
            if line.startswith("MemAvailable:")
        )
    free_r = min(free_r, state.get("available_ram_bytes", inf))
    configured_ram = state.get("limits", {}).get("ram")
    if configured_ram is not None:
        free_r = min(free_r, configured_ram - state["committed_ram_bytes"])
    now = time.time()
    rows = {r["job_key"]: r for r in state.get("jobs", []) if r["state"] not in END}

    def released(row):
        return when is not None and _finish(row, now) <= when

    if when is not None:
        for row in rows.values():
            if row["state"] in GRANTED and released(row):
                request, backend = row["request"], row["backend"]
                ranks = request.get("chips", 1) if backend == "npu" else 1
                free_t += ranks * request["threads"][backend]
                free_r += ranks * request["ram"][backend]
    used_t = used_r = workers = unbooked = 0
    for item in active.values():
        if _waiting(item) or _state(item) in END:
            continue
        work = item["work"]
        token = next(iter(item.get("keys", [])), None)
        row = rows.get(token) or item.get("receipt", {})
        if released(row):
            continue
        t, r = work["world"] * work["threads"], work["world"] * work["ram_mib"] * MIB
        used_t += t
        used_r += r
        workers += 1
        # Account/cluster available_* already subtracts live reservations. Either
        # the snapshot contains this job or it still needs to be charged locally.
        if token not in rows or rows[token]["state"] not in GRANTED:
            free_t -= t
            free_r -= r
            unbooked += 1
    for row in cap.get("prior_jobs", []):
        if not released(row):
            t, r = row["request"]["threads"]["cpu"], row["request"]["ram"]["cpu"]
            used_t += t
            used_r += r
            workers += 1
            if row["state"] not in GRANTED:
                free_t -= t
                free_r -= r
                unbooked += 1
    if limits.get("worker_limit") is not None:
        slots = limits["worker_limit"] - workers
    else:
        slots = inf
    account_slots = cap.get("free_cpu_workers", inf) - unbooked
    if when is not None and account_slots != inf:
        account_slots += sum(
            row["backend"] == "cpu" and row.get("target") == "auto" and released(row)
            for row in rows.values()
            if row["state"] in GRANTED
        )
    return max_t, max_r, max_t - used_t, max_r - used_r, free_t, free_r, slots, account_slots


def _chip_choices(work, report, active, *, after=False, avoid=()):
    """Use physical rank identities and subtract only outstanding HBM per worker."""
    status = report.get("runq_status", {})
    limits = status.get("limits", report.get("limits", {}))
    jobs = {r["job_key"]: r for r in status.get("jobs", []) if r["state"] in GRANTED}
    for item in active.values():
        receipt = item.get("receipt", {})
        if _state(item) in END or _waiting(item):
            continue
        token = next(iter(item.get("keys", [])), None)
        if token not in jobs:
            if not receipt.get("placements"):
                return []  # Wait for the authoritative physical positions of a new group.
            jobs[token] = receipt
    residents = defaultdict(list)
    for row in jobs.values():
        for place in row.get("placements") or []:
            residents[str(place["card"]), int(place["physical"])].append(row)
    until = time.time() + duration(work)
    holds = defaultdict(list)
    for h in status.get("chip_reservations", report.get("chip_reservations", [])):
        if not h.get("estimated_start_unix") or until > h["estimated_start_unix"]:
            holds[str(h["card"]), int(h["chip"])].append(h)
    # runq may still be opening board leases or establishing its future window.
    if any(_waiting(x) for x in active.values()) and not status.get(
        "chip_reservations", report.get("chip_reservations")
    ):
        return []
    wanted = work["hbm_mib"] * MIB
    exclusive = work["chip_mode"] == "exclusive"
    options = []
    for board_id, board in report["cards"].items():
        board_id = str(board_id)
        if (
            board.get("health", "OK") != "OK"
            or board_id in status.get("paused_cards", [])
            or exclusive
            and board.get("process_table_observed") is False
        ):
            continue
        card_ledger = status.get("cards", {}).get(board_id, {})
        board_limit = limits.get("card_workers", {}).get(board_id, limits.get("workers_per_card"))
        board_budget = limits.get("card_hbm", {}).get(board_id, limits.get("hbm"))
        physical_free = sum(c["total"] - c["used"] for c in board["chips"].values())
        board_free = min(physical_free, card_ledger.get("available_bytes", physical_free))
        board_peers = card_ledger.get(
            "active_workers", sum(len(v) for (b, _), v in residents.items() if b == board_id)
        )
        if after:
            board_free = sum(c["total"] for c in board["chips"].values())
            board_peers = 0
        protected = [h for (b, _), group in holds.items() if b == board_id for h in group]
        if board_budget is not None:
            board_free = min(board_free, board_budget) - sum(h["hbm_bytes"] for h in protected)
        board_slots = min(work["world"], board_free // wanted)
        if board_limit is not None:
            board_slots = min(board_slots, board_limit - board_peers - len(protected))
        choices = []
        for physical, chip in board["chips"].items():
            phy = int(physical)
            if chip["health"] != "OK" or chip["total"] < wanted or (int(board_id), phy) in avoid:
                continue
            peers = residents[board_id, phy]
            ledger = card_ledger.get("chip_capacity", {}).get(str(phy), {})
            procs = chip.get("processes", [])

            # The node's status includes runq unit names; a fallback receipt can be one
            # refresh newer. Its rank PID also identifies a directly observed process.
            def own(row, proc):
                pid = proc.get("pid")
                launch = row.get("launch") or {}
                return (
                    row.get("unit")
                    and proc.get("unit") == row["unit"]
                    or pid is not None
                    and (pid == row.get("pid") or pid in launch.get("pids", []))
                )

            actual = [sum(p.get("bytes") or 0 for p in procs if own(r, p)) for r in peers]
            unknown = [p for p in procs if not any(own(r, p) for r in peers)]
            requested = [p["request"]["hbm"] for p in peers]
            free = chip["total"] - chip["used"]
            if after:
                free = min(chip["total"], free + sum(actual))
                peers = []
            else:
                free -= sum(max(0, size - billed) for size, billed in zip(requested, actual))
                free = min(free, ledger.get("available_bytes", free))
            protection = holds[board_id, phy]
            busy = len(peers) if after else max(len(peers), ledger.get("active_workers", 0))
            occupied_exclusive = any(r["request"].get("chip_mode") == "exclusive" for r in peers)
            if not after:
                occupied_exclusive |= ledger.get("exclusive", False)
            if (
                exclusive
                and (unknown or busy or protection)
                or occupied_exclusive
                or any(h.get("exclusive") for h in protection)
            ):
                continue
            caps = [
                work["share_width"],
                limits.get("chip_workers", {}).get(str(phy), limits.get("workers_per_chip")),
                *(p["request"].get("max_chip_workers") for p in peers),
                *(h.get("chip_limit") for h in protection),
            ]
            if busy + len(protection) >= min(c for c in caps if c is not None):
                continue
            free -= sum(h["hbm_bytes"] for h in protection)
            if free >= wanted:
                choices.append((busy, -free, phy))
        choices.sort()
        for busy, negative_free, phy in choices[: max(0, board_slots)]:
            options.append((busy, negative_free, board_id, phy))
    cards = limits.get("cards")
    if cards is not None and (status.get("device_sample_at") is not None or not report["cards"]):
        used_boards = {b for (b, _), peers in residents.items() if peers}
        new_counts = defaultdict(int)
        for _, _, b, _ in options:
            if b not in used_boards:
                new_counts[b] += 1
        allowed = used_boards | set(
            sorted(new_counts, key=lambda b: (-new_counts[b], b))[: max(0, cards - len(used_boards))]
        )
        options = [opt for opt in options if opt[2] in allowed]
    return [dict(card=int(b), physical=p) for _, _, b, p in sorted(options)[: work["world"]]]


def offer(work, report, active, site_limits, *, avoid=()):
    """Claim only work this instance can fit or a single viable, protected future group."""
    n = work["world"]
    cpu = work["backend"] == "cpu"
    if not cpu:
        # A group this instance can never host must not reserve its CPU/RAM backfill window.
        chips = [(board, chip) for board in report["cards"].values() for chip in board["chips"].values()]
        if len(chips) < n:
            return None, "instance_chip_count"
        size = work["hbm_mib"] * MIB
        if sum(board.get("health", "OK") == "OK" and chip["health"] == "OK" and chip["total"] >= size
               for board, chip in chips) < n:
            return None, "instance_chip_health_or_hbm"
    t, r = n * work["threads"], n * work["ram_mib"] * MIB
    mt, mr, site_t, site_r, free_t, free_r, slots, cpu_slots = _host(report, active, site_limits)
    if t > mt:
        return None, "site_thread_capacity"
    if r > mr:
        return None, "site_ram_capacity"
    if slots < 1:
        return None, "site_worker_limit"
    if t > site_t or r > site_r:
        return None, "waiting_for_cpu_or_ram" if cpu else "waiting_for_site_host_budget"
    free = t <= free_t and r <= free_r and (not cpu or cpu_slots >= 1)
    held = any(_waiting(x) for x in active.values())
    hold = report.get("runq_status", {}).get("host_reservation") or report.get("host_reservation")
    if hold and (
        not hold.get("estimated_start_unix") or time.time() + duration(work) > hold["estimated_start_unix"]
    ):
        when = hold.get("estimated_start_unix")
        future = _host(report, active, site_limits, when)
        if future[4] < t + hold["threads"] or future[5] < r + hold["ram_bytes"]:
            return None, "protected_runq_host_start"
    if cpu:
        if free and not (held and not hold):
            return ["cpu"], "ready"
        if not held and t > 1 and not hold:
            return ["cpu"], "waiting_group"
        return None, "waiting_for_cpu_or_ram"
    choices = _chip_choices(work, report, active, avoid=avoid)
    if free and len(choices) == n:
        return choices, "ready"
    if (
        work.get("claim_mode") != "ready"
        and not held
        and active
        and (n > 1 or work["chip_mode"] == "exclusive")
        and all(_state(x) == "running" for x in active.values())
    ):
        later = _chip_choices(work, report, active, after=True)
        if len(later) == n:
            return later, "waiting_group"
    return None, "waiting_for_chip_group_hbm_or_host"


def _group_host_fits(tasks, report, active, limits, when):
    _, _, site_t, site_r, free_t, free_r, slots, _ = _host(report, active, limits, when)
    threads = sum(w["world"] * w["threads"] for w in tasks)
    ram = sum(w["world"] * w["ram_mib"] * MIB for w in tasks)
    return len(tasks) <= slots and threads <= min(site_t, free_t) and ram <= min(site_r, free_r)


def local_group_opening(work, report, active, limits):
    """Estimate a local opening without acquiring a task or creating a runq reservation."""
    if work["world"] <= 1 or not active or any(_state(item) != "running" for item in active.values()):
        return None
    if not _chip_choices(work, report, active):
        return None  # No eligible idle chip on which a filler could delay this group yet.
    status = report.get("runq_status", {})
    jobs = {row["job_key"]: row for row in status.get("jobs", []) if row["state"] in GRANTED}
    for item in active.values():
        jobs.setdefault(item["keys"][0], item.get("receipt", {}))
    now = time.time()
    board_ends = {}
    for row in jobs.values():
        if not row.get("placements") or row.get("state") != "running":
            return None
        end = _finish(row, now)
        for place in row["placements"]:
            board = int(place["card"])
            board_ends[board] = max(board_ends.get(board, 0), end)
    for when in sorted(set(board_ends.values()) - {inf}):
        if not _group_host_fits([work], report, active, limits, when):
            continue
        # Forecast only boards whose current host, board and chip reservations will
        # all be free. Boards still partly occupied can be admitted on live readings.
        avoid = {(int(b), int(p)) for b, card in report["cards"].items()
                 if board_ends.get(int(b), 0) > when for p in card["chips"]}
        group = _chip_choices(work, report, active, after=True, avoid=avoid)
        if len(group) == work["world"]:
            return dict(work=work, when=when, boards={p["card"] for p in group})
    return None


def target_offer(work, report, active, limits, opening, share_waits):
    """Admit now, while giving an idle peer and a higher-priority local gang first use."""
    avoid = set()
    if opening and time.time() + duration(work) > opening["when"]:
        # Keep the protected boards' aggregate limits as well as their chips
        # available. Other boards may start long jobs on the same host.
        if not _group_host_fits([opening["work"], work], report, active, limits, opening["when"]):
            return work, None, "protecting_local_group"
        avoid = {(int(b), int(p)) for b, card in report["cards"].items()
                 if int(b) in opening["boards"] for p in card["chips"]}
    boards, why = offer(work, report, active, limits, avoid=avoid)
    if not boards or work["chip_mode"] != "shared":
        share_waits.pop(work["name"], None)
        if not boards and avoid and offer(work, report, active, limits)[0]:
            why = "protecting_local_group"
        return work, boards, why
    # Keep a shareable request shareable after grant, even when starting alone.
    empty, _ = offer({**work, "chip_mode": "exclusive"}, report, active, limits, avoid=avoid)
    if empty:
        share_waits.pop(work["name"], None)
        return {**work, "start_empty": True}, empty, "ready"
    if work.get("sharing_mode") == "auto":
        now = time.monotonic()
        if now - share_waits.setdefault(work["name"], now) < PREFER_IDLE_SECONDS:
            return work, None, "preferring_idle_chips"
    return work, boards, why


@lru_cache(maxsize=2048)
def native_objects(release, fingerprint):
    """Frozen hydrate uses packaged base members, inline evidence, and external object bodies."""
    d = read(release / "native" / (fingerprint + ".json"))["descriptor"]
    base = release / "payload/bases" / d["source"]
    manifest = d.get("base_manifest") or read(base / "base.json")
    refs = {r["sha256"] for name, r in manifest["files"].items() if not (base / name).is_file()}
    refs.update(r["sha256"] for r in d["references"].values() if "bytes" not in r)
    return frozenset(refs)


def missing_inputs(study, w, objects, checkpoints):
    """Match execution's chosen parent and checkpoint; object presence may change on import."""
    prev = study.ledger.inspect(w["name"])[1] if key(w["name"]) in study.seen else None
    recovery = (prev or {}).get("recovery") or {}
    refs = set()
    if w["kind"] == "native":
        native = study.data["native"][w["model"]]
        refs.update(native_objects(study.release, native["fingerprint"]))
        resume = recovery.get("resume") or native.get("resume")
        if resume:
            refs.add(resume["sha256"])
    else:
        case = study.spec(w["binding"])["cases"][w["case"]]
        if case.get("parent"):
            refs.add(case["parent"]["sha256"])
        points = study.products

        def product(name):
            p = points.get((w["binding"], name))
            if p:
                refs.update(r["sha256"] for r in p["endpoint"]["checkpoints"])
                rec = p["records"].get("resume.json", {})
                refs.update(r["sha256"] for r in rec.get("ranks", []))
                if "prefix.json" in p["records"]:
                    refs.add(p["records"]["prefix.json"]["checkpoint"]["sha256"])

        if case.get("prefix_case"):
            product(case["prefix_case"] + "@1048576")
        if w["kind"] == "held":
            product(w["case"] + "@" + str(w["limit"]))
        else:
            rec = recovery.get("record") or study.initial_resume(w["binding"], w["case"], w["limit"])
            if rec and rec["tokens"] <= w["limit"]:
                refs.update(r["sha256"] for r in rec["ranks"])
            elif w["limit"] == 2097152:
                p = points.get((w["binding"], w["case"] + "@1179648"))
                if p:
                    refs.update(r["sha256"] for r in p["records"]["resume.json"]["ranks"])
    return sorted(
        h for h in refs if not (objects / h).is_file() and not (checkpoints / "objects" / h).is_file()
    )


@contextmanager
def session_directory(role, checkpoints, owner):
    if role == CPU:
        # Durable account workers keep reading this workspace after a controller loss.
        directory = checkpoints / "sessions" / owner
        directory.parent.mkdir(parents=True, exist_ok=True)
        with (directory.parent / "controller.lock").open("a") as lease:
            try:
                fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise RuntimeError("another local CPU dispatcher already serves this run directory") from exc
            directory.mkdir(exist_ok=False)
            yield directory
    else:
        with tempfile.TemporaryDirectory(prefix="tide-efs-") as directory:
            yield Path(directory)


def retire_workspace(checkpoints, owner, study):
    directory = checkpoints / "sessions" / owner
    if not directory.is_dir():
        return
    for name in study.seen.values():
        _, _, claim = study.ledger.inspect(name)
        if claim and claim["owner"] == owner:
            return
    shutil.rmtree(directory)


def cpu_opening(work, report, active, limits):
    now = time.time()
    rows = list(report.get("runq_status", {}).get("jobs", []))
    rows.extend(x.get("receipt", {}) for x in active.values())
    for end in sorted({_finish(r, now) for r in rows if r.get("state") in GRANTED} - {inf}):
        if cpu_backfill(None, work, end, report, active, limits):
            return end
    return None


def cpu_backfill(work, protected, opening, report, active, limits):
    if work and opening and time.time() + duration(work) <= opening:
        return True
    _, _, st, sr, ft, fr, slots, cpu_slots = _host(report, active, limits, opening)
    threads = protected["world"] * protected["threads"] + (work["world"] * work["threads"] if work else 0)
    ram = (protected["world"] * protected["ram_mib"] + (work["world"] * work["ram_mib"] if work else 0)) * MIB
    needed = 2 if work else 1
    return threads <= min(st, ft) and ram <= min(sr, fr) and needed <= min(slots, cpu_slots)
