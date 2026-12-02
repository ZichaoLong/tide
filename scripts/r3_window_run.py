#!/usr/bin/env python3
"""Run a finite calibration matrix on eight explicitly named account runq devices."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import fcntl
from functools import lru_cache
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import socket
import stat
from statistics import median
import subprocess
import sys
import tempfile
import time
import uuid

BARRIER_TIMEOUT = 180
END = {"completed", "cancelled", "failed", "blocked", "unconfirmed"}
IMAGE = "l00580095-torch2.10-cann9.1-r1-arm64:r1"
IMAGE_ID = "sha256:4a0866e8bc122e68c86efd2098638830fad9f056912b5a4446b3c86ea112cdfb"
MANIFEST = "sha256:99442d9e494fd9b7c7dd0c666c2598bcd076cf3084429a5f0967d4b6b1472c7f"
PYTHON = "/home/ma-user/anaconda3/envs/PyTorch-2.10.0/bin/python"
HERE = Path(__file__).resolve().parent
SOURCES = ("r3_window_run.py", "r3_window_worker.py", "tide_segmented_worker.py")


def load(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open("rb") as f:
        h = hashlib.sha256()
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        try:
            f.write((json.dumps(obj, sort_keys=True, allow_nan=False) + "\n").encode())
            f.flush()
            os.fsync(f.fileno())
            os.replace(tmp, path)
            parent = os.open(path.parent, os.O_DIRECTORY)
            try:
                os.fsync(parent)
            finally:
                os.close(parent)
        finally:
            tmp.unlink(missing_ok=True)


@contextmanager
def locked(root):
    with (root / "controller.lock").open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        yield


def command(argv, *, check=True, timeout=30):
    p = subprocess.run(
        [str(s) for s in argv], text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=timeout
    )
    if check and p.returncode:
        raise RuntimeError(f"{argv[0]} {argv[1]} exited {p.returncode}: {(p.stderr or p.stdout)[-1500:]}")
    return p


def docker(*args):
    # Never follow a caller's context to a remote or rootful daemon.
    return ["/usr/local/bin/docker", "--host", f"unix:///run/user/{os.getuid()}/docker.sock", *args]


def pinned_image():
    security = json.loads(command(docker("info", "--format", "{{json .SecurityOptions}}")).stdout)
    if "name=rootless" not in security:
        raise ValueError("the account rootless Docker daemon is required")
    identity = command(docker("image", "inspect", "--format", "{{.Id}}", IMAGE)).stdout.strip()
    if identity != IMAGE_ID:
        raise ValueError(
            f"expected Docker config {IMAGE_ID}, found {identity}; load the verified target image"
        )
    return identity


def storage(root):
    executable = Path.home() / ".local/bin/runq"
    script = (
        "import json,sys; from pathlib import Path; sys.path.insert(0,sys.argv[1]); "
        "from runqlib.host import disk_capacity; print(json.dumps(disk_capacity({Path(sys.argv[2])})))"
    )
    return json.loads(
        command([sys.executable, "-I", "-B", "-c", script, executable.resolve().parent, root]).stdout
    )


def prerequisites(row):
    return [*row["dependencies"], *row.get("after_acceptance", [])]


def matrix(path):
    tasks = load(path)["tasks"]
    rows = {}
    for r in tasks:
        name = r["id"]
        if (
            not name
            or name in (".", "..")
            or Path(name).name != name
            or name in rows
            or r["mode"] not in {"prefix", "probe", "screen", "anchor"}
        ):
            raise ValueError(f"invalid or duplicate matrix task {name}")
        for f in ("ranks", "threads_per_rank", "ram_mib_per_rank", "hbm_mib_per_rank", "expected_seconds"):
            if type(r[f]) not in (int, float) or not math.isfinite(r[f]) or r[f] <= 0:
                raise ValueError(f"{name}: invalid {f}")
            if f != "expected_seconds" and type(r[f]) is not int:
                raise ValueError(f"{name}: {f} must be integral")
        if r["ranks"] > 8 or type(r["priority"]) is not int or type(r["optional"]) is not bool:
            raise ValueError(f"invalid row {name}")
        rows[name] = r
    resolved = set()
    while len(resolved) < len(rows):
        more = {n for n, r in rows.items() if n not in resolved and set(prerequisites(r)) <= resolved}
        if not more:
            raise ValueError("missing or cyclic task prerequisites")
        resolved.update(more)
    return rows


def device_ids(text, count=8):
    try:
        ids = [int(x) for x in text.split(",")]
    except (ValueError, AttributeError):
        raise ValueError("give comma-separated physical device IDs") from None
    if not 1 <= count <= 8 or len(ids) != count or len(set(ids)) != count or min(ids) < 0:
        raise ValueError(f"give {count} distinct nonnegative physical device IDs")
    return ids


def unit(root):
    return "tide-r3-window-" + hashlib.sha256(str(root).encode()).hexdigest()[:16]


def uid_key(cfg, name, g, rank):
    short = hashlib.sha256(name.encode()).hexdigest()[:16]
    return f"r3w-{cfg['window']}-{short}-g{g}-r{rank}"


def folder(root, name, g):
    return root / "attempts" / name / f"g{g}"


def name_for(cfg, attempt, rank):
    return uid_key(cfg, attempt["task"], attempt["generation"], rank)


def end_time(cfg):
    """Use infinity only for local time comparisons. The durable deadline can be null."""
    return math.inf if cfg["deadline"] is None else cfg["deadline"]


def code_dir(root, record):
    revision = record.get("launcher_revision")
    if revision is None:
        return root / "code"
    if not re.fullmatch(r"[a-f0-9]{64}", revision):
        raise ValueError("invalid pinned launcher revision")
    return root / "code" / revision


def timing_placement(root, job, attempt):
    """Classify the samples for the full training interval recorded in the worker receipt."""
    generation, devices = attempt["generation"], attempt["devices"]
    path = folder(root, job["id"], generation) / "coverage.json"
    if not path.is_file():
        return dict(status="unobserved")
    try:
        ranks = load(path)["ranks"]
        if set(ranks) != {str(i) for i in range(len(devices))}:
            raise ValueError("partial rank sampling")
        for i, device in enumerate(devices):
            s = ranks[str(i)]
            counts = [s[k] for k in ("clean", "interference", "unknown")]
            peak = s.get("peak_hbm_bytes", 0)
            if (s["physical_chip"] != device or any(type(n) is not int or n < 0 for n in [*counts, s["samples"]])
                    or sum(counts) != s["samples"] or type(peak) is not int or peak < 0):
                raise ValueError("inconsistent rank sampling")
        if any(s["interference"] for s in ranks.values()):
            return dict(status="interference", ranks=ranks)
        if not all(s["clean"] for s in ranks.values()):
            return dict(status="unobserved", ranks=ranks)
        if generation > 1:
            # Window.begin carries seconds across same-task checkpoints. An IPC failure before
            # any training checkpoint carries nothing. A continuation needs evidence for its prior time.
            if attempt.get("begin_tokens", math.inf) > job["start_tokens"]:
                return dict(status="unverified", ranks=ranks, reason="training continued across generations")
            directory = root / "jobs" / job["id"] / "generations"
            for prior in directory.iterdir():
                if not prior.name.isdigit() or int(prior.name) >= generation:
                    continue
                area = prior / "models" / job["binding"] / "out" / job["case"]
                for checkpoint in area.glob("resume*.json"):
                    for part in load(checkpoint)["ranks"]:
                        usage = part.get("window_usage", {})
                        if usage.get("task") == job["id"] and usage["seconds"] > 0:
                            return dict(status="unverified", ranks=ranks, reason="earlier timed checkpoint")
        return dict(status="sampled_exclusive", ranks=ranks)
    except (OSError, ValueError, KeyError, TypeError) as error:
        return dict(status="unverified", reason=str(error))


def upgrade_launcher(root):
    """Keep live generations on their pinned code. Change only the dispatcher and future tickets."""
    controller = unit(root) + ".service"
    with locked(root):
        cfg = load(root / "window-state.json")
        previous = cfg.get("launcher_revision")
        if sha(root / "window.json") != cfg["plan_sha256"]:
            raise ValueError("active scientific plan differs from its manifest")
        paths = {n: (HERE if n == "r3_window_run.py" else root / "code") / n for n in SOURCES}
        source = {name: sha(path) for name, path in paths.items()}
        if any(source[n] != cfg["source"][n] for n in SOURCES if n != "r3_window_run.py"):
            raise ValueError("a launcher upgrade must use the active training and segmented worker versions")
        revision = source["r3_window_run.py"]
        updated = {**cfg, "launcher_revision": revision}
        if cfg.get("backfill_planner") or cfg.get("backfill_min_seconds") is not None:
            updated["backfill_planner"] = installed_planner()
        dst = code_dir(root, updated)
        if not dst.exists():
            tmp = Path(tempfile.mkdtemp(dir=root / "code"))
            try:
                for name in SOURCES:
                    shutil.copyfile(paths[name], tmp / name)
                tmp.rename(dst)
            finally:
                if tmp.exists():
                    shutil.rmtree(tmp)
        if any(sha(dst / n) != h for n, h in source.items()):
            raise ValueError("changed launcher revision")
        active = command(
            ["systemctl", "--user", "is-active", "--quiet", controller], check=False
        ).returncode == 0
        state = load(root / "controller.json")["state"]
        dispatch = not cfg["paused"] and state in ("ready", "running") and time.time() < end_time(cfg)
        if active and previous != revision and dispatch:
            # runq reservations and container processes have their own units. The lock fences cycle().
            command(["systemctl", "--user", "stop", controller])
        if updated != cfg:
            write(root / "window-state.json", updated)
        if dispatch and (not active or previous != revision):
            try:
                service(root, updated)
            except Exception:
                write(root / "window-state.json", cfg)
                if active and previous != revision:
                    command(["systemctl", "--user", "stop", controller], check=False)
                    service(root, cfg)
                raise
    return dict(window=cfg["window"], previous_revision=previous or cfg["source"]["r3_window_run.py"],
                launcher_revision=revision, frozen_worker_sha256=source["r3_window_worker.py"],
                backfill_planner=updated.get("backfill_planner"))


def service(root, cfg):
    base = unit(root)
    logfile = root / "controller.log"
    script = code_dir(root, cfg) / "r3_window_run.py"
    # A separate one-shot deadline timer still cancels queued ranks if the dispatcher is down.
    timer = base + "-expire"
    if cfg["deadline"] is not None and command(
        ["systemctl", "--user", "is-active", "--quiet", timer + ".timer"], check=False
    ).returncode:
        command(
            [
                "systemd-run",
                "--user",
                "--collect",
                "--unit",
                timer,
                "--on-calendar=@" + str(math.ceil(cfg["deadline"])),
                "--timer-property=AccuracySec=1s",
                "--slice=background.slice",
                sys.executable,
                "-B",
                script,
                "_expire",
                "--run-dir",
                root,
            ]
        )
    if command(["systemctl", "--user", "is-active", "--quiet", base + ".service"], check=False).returncode:
        command(
            [
                "systemd-run",
                "--user",
                "--collect",
                "--unit",
                base,
                "--service-type=exec",
                "--slice=background.slice",
                "--working-directory=" + str(root),
                "--property=Restart=on-failure",
                "--property=RestartSec=8",
                "--property=TimeoutStopSec=15",
                "--property=StandardOutput=append:" + str(logfile),
                "--property=StandardError=append:" + str(logfile),
                sys.executable,
                "-B",
                script,
                "_serve",
                "--run-dir",
                root,
            ]
        )
    props = command(
        [
            "systemctl",
            "--user",
            "show",
            base + ".service",
            "-p",
            "Slice",
            "-p",
            "ControlGroup",
            "-p",
            "MainPID",
        ]
    ).stdout
    if "Slice=background.slice" not in props:
        raise RuntimeError("controller did not start in background.slice: " + props)
    return base + ".service"


def start(args, *, dry=False):
    root = args.run_dir.expanduser().resolve()
    plan = args.plan.expanduser().resolve(strict=True)
    release = args.release.expanduser().resolve(strict=True)
    objects = args.objects.expanduser().resolve(strict=True)
    if not objects.is_dir():
        raise ValueError("object directory missing")
    frozen = load(plan)
    devices = device_ids(args.devices, frozen.get("devices", 8))
    if (
        frozen.get("stop_condition") != "selected_tasks_terminal"
        or frozen.get("image_config") != IMAGE_ID
        or frozen.get("source_release") != sha(release / "release.json")
    ):
        raise ValueError("matrix release, target image or window binding differs")
    if args.max_hours is not None and (args.max_hours <= 0 or not math.isfinite(args.max_hours * 3600)):
        raise ValueError("--max-hours requires a positive finite duration")
    rows = matrix(plan)
    ident = dict(
        plan_sha256=sha(plan),
        release_sha256=sha(release / "release.json"),
        release=str(release),
        objects=str(objects),
        devices=devices,
        image=IMAGE,
        image_id=IMAGE_ID,
        image_manifest=MANIFEST,
    )
    if dry:
        return {
            "requests": [
                {
                    k: r[k]
                    for k in (
                        "id",
                        "ranks",
                        "ram_mib_per_rank",
                        "hbm_mib_per_rank",
                        "priority",
                        "dependencies",
                    )
                }
                for r in sorted(rows.values(), key=lambda r: r["priority"])
                if enabled(dict(include_optional=args.include_optional), r)
            ],
            **ident,
            "max_hours": args.max_hours,
            "run_dir": str(root),
        }
    pinned_image()
    absent = [
        h
        for h, size in frozen["objects"].items()
        if not (objects / h).is_file() or (objects / h).stat().st_size != size
    ]
    if absent:
        raise ValueError("missing or wrong-size frozen input objects: " + ", ".join(absent))
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    disk = storage(root)
    cfgpath = root / "window-state.json"
    with locked(root):
        if cfgpath.is_file():
            cfg = load(cfgpath)
            if any(cfg[k] != v for k, v in ident.items()):
                raise ValueError("window identity changed; use its original arguments")
            if args.max_hours is not None and args.max_hours != cfg["max_hours"]:
                raise ValueError("--max-hours is set on first start; resume uses the original limit")
            if cfg.get("expired") or time.time() >= end_time(cfg):
                raise ValueError("the explicitly configured time limit has elapsed")
            if sha(root / "window.json") != cfg["plan_sha256"] or any(
                sha(root / "code" / p) != h for p, h in cfg["source"].items()
            ):
                raise ValueError("the frozen window code or plan changed")
            if cfg.get("launcher_revision"):
                expected = {**cfg["source"], "r3_window_run.py": cfg["launcher_revision"]}
                if any(sha(code_dir(root, cfg) / p) != h for p, h in expected.items()):
                    raise ValueError("the pinned launcher revision changed")
            cfg["paused"] = False
            if args.include_optional:
                cfg["include_optional"] = True
        else:
            if (root / "jobs").exists() or (root / "attempts").exists():
                raise ValueError("existing result directory lacks its window identity")
            (root / "code").mkdir(exist_ok=True)
            for name in SOURCES:
                shutil.copyfile(HERE / name, root / "code" / name)
            shutil.copyfile(plan, root / "window.json")
            start_time = time.time()
            cfg = dict(
                **ident,
                window=uuid.uuid4().hex[:16],
                started=start_time,
                max_hours=args.max_hours,
                deadline=None if args.max_hours is None else start_time + args.max_hours * 3600,
                review_after=start_time + frozen["review_after_seconds"],
                storage=disk,
                source={n: sha(root / "code" / n) for n in SOURCES},
                paused=False,
                include_optional=bool(args.include_optional),
                backfill_min_seconds=1800,
                backfill_planner=installed_planner(),
            )
            write(
                root / "allocation.json",
                dict(
                    name="r3w-" + cfg["window"],
                    kind="efs",
                    host=socket.gethostname(),
                    site="local-window-npu",
                    image=IMAGE,
                    image_digest=MANIFEST,
                    release=cfg["release_sha256"],
                ),
            )
            write(root / "controller.json", {"tasks": {}, "state": "ready", "observed": start_time})
        write(cfgpath, cfg)
    return dict(
        unit=service(root, cfg),
        run_dir=str(root),
        started=cfg["started"],
        deadline=cfg["deadline"],
        devices=devices,
    )


def runq(*args, check=True):
    home = Path.home()
    p = command(
        [home / ".local/bin/runq", "--root", home / ".local/state/runq", "--json", *args],
        check=check,
        timeout=60,
    )
    return json.loads(p.stdout) if p.returncode == 0 else None


def available(cfg, inv, queue, occupied):
    free = {}
    for d in cfg["devices"]:
        if d in occupied:
            continue
        hw = inv.get(str(d), {})
        cap = queue["cards"].get(str(d), {})
        if (
            hw.get("health") != "OK"
            or hw.get("processes")
            or hw.get("process_table_observed") is False
            or cap.get("active_workers")
        ):
            continue
        raw = hw["total"] - hw["used"]
        free[d] = min(raw, cap.get("available_bytes", raw)) // (2**20)
    return free


def inventory_snapshot(cfg, inv, queue, occupied, threads, ram, now):
    free = available(cfg, inv, queue, occupied)
    cards = {}
    for dev in cfg["devices"]:
        hw = inv.get(str(dev), {})
        cap = queue["cards"].get(str(dev), {})
        total, used = hw.get("total"), hw.get("used")
        headroom = None
        if total is not None and used is not None:
            headroom = min(total - used, cap.get("available_bytes", total - used)) // 2**20
        if dev in occupied:
            state = "window allocation"
        elif hw.get("health") != "OK" or hw.get("process_table_observed") is False:
            state = "device unavailable or unobserved"
        elif hw.get("processes") or cap.get("active_workers"):
            state = "occupied outside this window"
        else:
            state = "available"
        cards[str(dev)] = dict(
            state=state,
            hbm_headroom_mib=headroom,
            total_hbm_mib=total // 2**20 if total is not None else None,
        )
    return free, dict(
        at=now, devices=cards, host_available_threads=threads, host_available_ram_mib=ram // 2**20
    )


def failed_dependencies(rows, tasks):
    @lru_cache(maxsize=None)
    def failed(name):
        hits = set()
        for parent in prerequisites(rows[name]):
            state = tasks.get(parent, {}).get("state")
            if state == "failed":
                hits.add(parent)
            elif state != "accepted":
                hits.update(failed(parent))
        return hits

    return {name: sorted(hits) for name in rows if (hits := failed(name))}


def group_can_fit(row, devices):
    # Missing capacity samples can recover; only positive driver totals prove a shape cannot fit.
    totals = (card["total_hbm_mib"] for card in devices.values())
    return sum(not total or total >= row["hbm_mib_per_rank"] for total in totals) >= row["ranks"]


def admission_reason(row, tasks, failed, inventory):
    name = row["id"]
    if name in failed:
        return {"reason": "failed prerequisites", "dependencies": failed[name]}
    pending = [dep for dep in prerequisites(row) if tasks.get(dep, {}).get("state") != "accepted"]
    if pending:
        return {"reason": "waiting for prerequisites", "dependencies": pending}
    request = dict(ranks=row["ranks"], hbm_mib_per_rank=row["hbm_mib_per_rank"])
    if not inventory:
        return {"reason": "awaiting first device sample", **request}
    devices = inventory["devices"]
    occupied = {
        str(d) for a in tasks.values() if a["state"] in ("reserving", "running") for d in a["devices"]
    }
    free = {d for d, v in devices.items() if v["state"] == "available" and d not in occupied}
    fits = sorted(int(d) for d in free if (devices[d]["hbm_headroom_mib"] or 0) >= row["hbm_mib_per_rank"])
    if not group_can_fit(row, devices):
        reason = "requested HBM exceeds physical capacity on enough selected devices"
    elif len(free) < row["ranks"]:
        reason = "waiting for a full group of free devices"
    elif len(fits) < row["ranks"]:
        reason = "insufficient sampled HBM headroom per rank"
    elif inventory["host_available_threads"] < row["threads_per_rank"] * row["ranks"]:
        reason = "insufficient available CPU threads"
    elif inventory["host_available_ram_mib"] < row["ram_mib_per_rank"] * row["ranks"]:
        reason = "insufficient available host RAM"
    else:
        reason = "eligible, waiting for priority or group backfill"
    return dict(reason=reason, sample_at=inventory["at"], fitting_devices=fits, **request)


def running_finishes(root, rows, active, now):
    finishes = {}
    for a in active:
        if a["state"] != "running":
            continue
        name = a["task"]
        row = rows[name]
        path = root / "jobs" / name / "progress.json"
        if not path.is_file():
            continue
        p = load(path)
        if p.get("generation") != a["generation"] or not p.get("tokens") or not row.get("eval_tps"):
            continue
        delta = p["tokens"] - a["begin_tokens"]
        elapsed = p.get("at", now) - a["started"]
        if delta > 0 and elapsed > 0:
            remaining = max(0, row["target_tokens"] - p["tokens"])
            finishes[name] = max(now, p.get("at", now) + remaining * elapsed / delta
                                 + row["eval_tokens"] / row["eval_tps"])
    return finishes


def assignment(rows, state, free, optional, *, threads=math.inf, ram=math.inf, inventory=None,
               finishes=None, holds=None, now=None, candidates=None):
    done = {k for k, v in state.items() if v["state"] == "accepted"}
    choices = []
    now = time.time() if now is None else now
    openings = {d: h["opens_at"] if h["opens_at"] is not None else now
                for d, h in (holds or {}).items() if d in free}
    order = sorted(rows if candidates is None else candidates, key=lambda n: (rows[n]["priority"], n))
    for n in order:
        r = rows[n]
        if (
            state.get(n, {}).get("state", "pending") not in ("pending", "retry")
            or state.get(n, {}).get("after", 0) > now
            or not set(prerequisites(r)) <= done
            or r["optional"]
            and not optional
        ):
            continue
        allowed = [
            d
            for d, hbm in free.items()
            if hbm >= r["hbm_mib_per_rank"] and (
                now + r["expected_seconds"] <= openings.get(d, math.inf)
                or holds and d in holds and holds[d]["task"] == n)
        ]
        if len(allowed) < r["ranks"]:
            releases = []
            for key, attempt in state.items():
                if attempt["state"] != "running" or attempt.get("loan") or key not in rows:
                    continue
                prior = rows[key]
                projected_finish = (finishes or {}).get(key, attempt.get("started", now) + prior["expected_seconds"])
                for device in attempt["devices"]:
                    sample = (inventory or {}).get(str(device), {})
                    future_hbm = prior["hbm_mib_per_rank"] + (sample.get("hbm_headroom_mib") or 0)
                    if min(future_hbm, sample.get("total_hbm_mib") or future_hbm) >= r["hbm_mib_per_rank"]:
                        releases.append(projected_finish)
            releases.sort()
            need = r["ranks"] - len(allowed)
            if len(releases) >= need:
                # Permit a shorter job to leave before the complete group can start.
                for d in allowed:
                    opening = max(now, releases[need - 1])
                    if opening < openings.get(d, math.inf):
                        openings[d] = opening
                        if holds is not None:
                            holds[d] = {"task": n, "opens_at": opening}
            continue
        t = r["threads_per_rank"] * r["ranks"]
        m = r["ram_mib_per_rank"] * r["ranks"] * 2**20
        if t > threads or m > ram:
            continue
        picked = allowed[: r["ranks"]]
        choices.append((n, picked))
        threads -= t
        ram -= m
        for d in picked:
            free.pop(d)
    return choices


def ready_rows(rows, tasks, now):
    return sorted(
        (r for name, r in rows.items()
         if tasks.get(name, {}).get("state", "pending") in ("pending", "retry")
         and tasks.get(name, {}).get("after", 0) <= now
         and all(tasks.get(dep, {}).get("state") == "accepted" for dep in prerequisites(r))),
        key=lambda r: (r["priority"], r["id"]),
    )


@lru_cache(maxsize=4)
def backfill_planner(path):
    spec = importlib.util.spec_from_file_location("runq_checkpoint_backfill", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def installed_planner():
    release = (Path.home() / ".local/bin/runq").resolve().parent
    path = release / "runqlib/checkpoint_backfill.py"
    if not path.is_file():
        raise ValueError("the installed runq needs checkpoint backfill support")
    return str(path)


def resource_request(row):
    return dict(task=row["id"], chips=row["ranks"], hbm_mib=row["hbm_mib_per_rank"],
                threads=row["threads_per_rank"] * row["ranks"], ram_mib=row["ram_mib_per_rank"] * row["ranks"])


def group_holds(rows, tasks, groups, free, inventory, finishes, borrowers, previous, now):
    """Keep live reservations through loans, temporary loss of the ETA, and controller restarts."""
    remembered = {int(d): h for d, h in (previous or {}).items()}
    virtual = dict(free)
    for attempt in tasks.values():
        if attempt["state"] in ("reserving", "running") and attempt.get("loan"):
            dev = attempt["devices"][0]
            remembered.setdefault(dev, attempt["loan"])
            # Missing ownership evidence can protect a reservation, but cannot trigger a recall.
            reserved_for = rows.get(attempt["loan"]["task"], {})
            estimate = inventory.get(str(dev), {}).get("total_hbm_mib") or reserved_for.get("hbm_mib_per_rank", 0)
            virtual[dev] = borrowers.get(dev, {}).get("hbm_mib", estimate)
    if not groups or not remembered:
        return {}
    holds = {}
    projected = assignment(rows, tasks, virtual, True, inventory=inventory, finishes=finishes,
                           holds=holds, now=now, candidates=groups)
    for name, devices in projected:
        for dev in devices:
            holds[dev] = dict(task=name, opens_at=now)
    renewed = {hold["task"] for hold in holds.values()}
    for dev, hold in remembered.items():
        name = hold["task"]
        if name in groups and name not in renewed and group_can_fit(rows[name], inventory):
            holds.setdefault(dev, dict(task=name, opens_at=None))
    return holds


def loan_schedule(rows, tasks, free, inventory, finishes, borrowers, threads, ram, now, minimum, returning,
                  planner_path=None, previous_holds=None):
    """Protect an actual group before lending its forecast idle chips. All sizes except ram are in MiB."""
    ready = ready_rows(rows, tasks, now)
    groups = [r for r in ready if r["ranks"] > 1]
    # Finish a recall across dispatcher restarts and staggered worker exits.
    if returning and any(r["id"] == returning["task"] for r in groups):
        groups.sort(key=lambda r: r["id"] != returning["task"])
    else:
        returning = None
    starts = []
    recall = None
    placement = None
    if (borrowers or returning) and groups:
        planner = backfill_planner(planner_path or installed_planner())
        if returning and any(tasks.get(n, {}).get("generation") == g and
                             tasks[n]["state"] in ("running", "reserving")
                             for n, g in returning["victims"].items()):
            # A notice is irreversible. Replay it, also allowing a fresh, entirely idle group.
            placement = planner.select_group([resource_request(groups[0])], free, {}, threads, ram / 2**20)
            if not placement:
                placement = returning
        else:
            placement = planner.select_group([resource_request(r) for r in groups], free, borrowers,
                                             threads, ram / 2**20)
    if placement:
        target = rows[placement["task"]]
        if placement["victims"]:
            recall = placement
            for device in placement["devices"]:
                free.pop(device, None)
        elif returning and target["id"] == returning["task"]:
            starts.append((target["id"], placement["devices"]))
            for device in placement["devices"]:
                free.pop(device)
            threads -= target["ranks"] * target["threads_per_rank"]
            ram -= target["ranks"] * target["ram_mib_per_rank"] * 2**20
    reserved = {name for name, _ in starts}
    if recall:
        reserved.add(recall["task"])
        target = rows[recall["task"]]
        returning_resources = [v for v in borrowers.values() if recall["victims"].get(v["task"]) == v["generation"]]
        threads = max(0, threads - max(0, target["ranks"] * target["threads_per_rank"]
                                      - sum(v["threads"] for v in returning_resources)))
        ram = max(0, ram - max(0, target["ranks"] * target["ram_mib_per_rank"] * 2**20
                               - sum(v["ram_mib"] * 2**20 for v in returning_resources)))
    ordinary = {n: r for n, r in rows.items() if n not in reserved}
    holds = {}
    if not recall:
        holds = group_holds(rows, tasks, {r["id"] for r in groups if r["id"] not in reserved},
                            free, inventory, finishes, borrowers, previous_holds, now)
    normal = assignment(ordinary, tasks, free, True, threads=threads, ram=ram,
                        inventory=inventory, finishes=finishes, holds=holds, now=now)
    starts.extend(normal)
    loans = {}
    if minimum is not None and not recall and free and holds:
        scheduled = {n for n, _ in starts}
        threads -= sum(rows[n]["threads_per_rank"] * len(ds) for n, ds in normal)
        ram -= sum(rows[n]["ram_mib_per_rank"] * len(ds) * 2**20 for n, ds in normal)
        candidates = [resource_request(r) for r in ready
                      if r["id"] not in scheduled and r["mode"] == "prefix" and r["ranks"] == 1]
        if candidates:
            planner = backfill_planner(planner_path or installed_planner())
            for choice in planner.select_loans(candidates, free, holds, threads, ram / 2**20, minimum, now):
                starts.append((choice["task"], [choice["device"]]))
                loans[choice["task"]] = {**choice["reservation"], "at": now}
    return starts, loans, holds, recall


def submit_args(root, cfg, row, a, rank, now):
    timeout = []
    if cfg["deadline"] is not None:
        timeout = ["--timeout", str(max(1, math.floor(cfg["deadline"] - now) - 1))]
    return [
        "submit",
        "--target",
        "npu:" + str(a["devices"][rank]),
        "--backend",
        "npu",
        "--key",
        name_for(cfg, a, rank),
        "--priority",
        str(100000 - row["priority"]),
        "--chip-mode",
        "exclusive",
        "--max-chip-workers",
        "1",
        "--threads",
        str(row["threads_per_rank"]),
        "--ram-mib",
        str(row["ram_mib_per_rank"]),
        "--hbm-mib",
        str(row["hbm_mib_per_rank"]),
        "--estimated-seconds",
        str(max(1, math.ceil(row["expected_seconds"]))),
        *timeout,
        "--metadata",
        json.dumps({"window": cfg["window"], "task": row["id"], "generation": a["generation"], "rank": rank}),
        "--",
        sys.executable,
        "-B",
        str(code_dir(root, a) / "r3_window_run.py"),
        "_rank",
        "--run-dir",
        str(root),
        "--task",
        row["id"],
        "--generation",
        str(a["generation"]),
        "--rank",
        str(rank),
    ]


def docker_info(name):
    p = command(docker("container", "inspect", name), check=False)
    if p.returncode and ("no such" in p.stderr.lower() or "not found" in p.stderr.lower()):
        return None
    if p.returncode:
        raise RuntimeError(p.stderr.strip())
    return json.loads(p.stdout)[0]


def remove_container(name, cfg):
    meta = docker_info(name)
    if meta:
        labels = meta["Config"].get("Labels") or {}
        if labels.get("tide.window") != cfg["window"] or labels.get("tide.rank") != name:
            raise ValueError("container ownership does not match " + name)
        result = command(docker("rm", "-f", meta["Id"]), check=False)
        if result.returncode and docker_info(name) is not None:
            raise RuntimeError(result.stderr.strip())


def env_for(root, cfg, a, rank, row, job_id=None):
    start = a["port"]
    dev = a["devices"][rank]
    return dict(
        RUNQ_JOB_ID=job_id if job_id is not None else os.environ["RUNQ_JOB_ID"],
        RUNQ_THREADS=str(row["threads_per_rank"]),
        RUNQ_RANK=str(rank),
        RUNQ_WORLD_SIZE=str(row["ranks"]),
        RUNQ_DEVICE="npu:0",
        RUNQ_PHYSICAL_CHIP=str(dev),
        RUNQ_PHYSICAL_DEVICE=str(dev),
        MAFLOW_RUN="r3w-" + cfg["window"],
        MAFLOW_WORK=str(root),
        TIDE_EFS_ALLOCATION=str(root / "allocation.json"),
        TIDE_R3_SITE="local-window-npu",
        TIDE_EFS_STATIC="1",
        HCCL_NPU_SOCKET_PORT_RANGE=f"{start}-{start + 23}",
        HCCL_HOST_SOCKET_PORT_RANGE=f"{start + 24}-{start + 47}",
        MASTER_ADDR="127.0.0.1",
        MASTER_PORT=str(start + 48),
        OMP_NUM_THREADS=str(row["threads_per_rank"]),
        MKL_NUM_THREADS=str(row["threads_per_rank"]),
        OPENBLAS_NUM_THREADS="1",
        PYTHONDONTWRITEBYTECODE="1",
        HOME="/root",
        ASCEND_VISIBLE_DEVICES=str(dev),
    )


def mount(path, dest=None, writable=False):
    field = str(path)
    target = str(dest or path)
    if "," in field or "," in target:
        raise ValueError("bind mount paths may not contain comma")
    return ["--mount", f"type=bind,src={field},dst={target}" + ("" if writable else ",readonly")]


def create_args(root, cfg, a, rank, row):
    dev = a["devices"][rank]
    name = name_for(cfg, a, rank)
    argv = docker(
        "create",
        "--name",
        name,
        "--label",
        "tide.window=" + cfg["window"],
        "--label",
        "tide.rank=" + name,
        "--init",
        "--user",
        "0:0",
        "--network",
        "host",
        "--ipc",
        "host",
        "--hostname",
        socket.gethostname(),
        "--restart=no",
        "--stop-timeout",
        "4",
        "--workdir",
        str(root),
    )
    devices = a["devices"] if a.get("group_container") else [dev]
    compute = [f"/dev/davinci{d}" for d in devices]
    for device in [*compute, "/dev/davinci_manager", "/dev/devmm_svm", "/dev/hisi_hdc"]:
        # Bind the actual char inode. Rootless cgroup-v1 cannot mknod a new accelerator node.
        argv += mount(device, writable=True)
    for path in [
        "/usr/local/Ascend/driver",
        "/usr/local/sbin/npu-smi",
        "/etc/hccn.conf",
        "/etc/ascend_install.info",
    ]:
        if Path(path).exists():
            argv += mount(path)
    for path in {cfg["objects"], cfg["release"]}:
        argv += mount(path)
    argv += mount(root, writable=True)
    env = env_for(root, cfg, a, rank, row)
    env["ASCEND_VISIBLE_DEVICES"] = ",".join(map(str, devices))
    for k, v in env.items():
        argv += ["--env", k + "=" + v]
    return argv + [
        "--entrypoint",
        PYTHON,
        IMAGE_ID,
        "-B",
        str(code_dir(root, a) / "r3_window_run.py"),
        "_group" if a.get("group_container") else "_inside",
        "--run-dir",
        str(root),
        "--task",
        row["id"],
        "--generation",
        str(a["generation"]),
        "--rank",
        str(rank),
    ]


def container_group(root, cfg, a, row):
    """Run all HCCL peers in one PID and device namespace, holding each account grant until exit."""
    base = folder(root, row["id"], a["generation"])
    procs = []
    first_failed = []
    try:
        for rank, dev in enumerate(a["devices"]):
            ticket = load(base / f"ready-{rank}.json")
            if ticket["physical"] != dev or ticket["key"] != name_for(cfg, a, rank):
                raise ValueError("group grant differs from its rank ticket")
            env = {**os.environ, **env_for(root, cfg, a, rank, row, str(ticket["runq_id"]))}
            env["ASCEND_VISIBLE_DEVICES"] = ",".join(map(str, a["devices"]))
            cmd = [PYTHON, "-B", str(code_dir(root, a) / "r3_window_run.py"), "_inside",
                   "--run-dir", str(root), "--task", row["id"], "--generation", str(a["generation"]),
                   "--rank", str(rank)]
            with (base / f"rank-{rank}.log").open("ab", buffering=0) as log:
                procs.append(subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT))
        while True:
            codes = [p.poll() for p in procs]
            first_failed = [rank for rank, rc in enumerate(codes) if rc not in (0, None)]
            if first_failed:
                return max(1, codes[first_failed[0]])
            if all(rc is not None for rc in codes):
                return 0
            time.sleep(.25)
    finally:
        for proc in procs:
            if proc.poll() is None:
                proc.kill()
            proc.wait()
        write(base / "group-rank-exits.json", dict(
            returncodes=[p.returncode for p in procs], first_failed_ranks=first_failed,
        ))


def container_rank(root, cfg, a, row, rank):
    dev = a["devices"][rank]
    deadline = end_time(cfg)
    visible = sorted(int(p.name[7:]) for p in Path("/dev").glob("davinci[0-9]*") if p.name[7:].isdigit())
    expected = sorted(a["devices"]) if a.get("group_container") else [dev]
    if visible != expected or not all(stat.S_ISCHR(Path(f"/dev/davinci{i}").stat().st_mode) for i in visible):
        raise ValueError("wrong container compute device namespace")
    port = a["port"]
    base = folder(root, row["id"], a["generation"])
    host = load(base / f"host-map-{rank}.json")
    if host["physical"] != dev:
        raise ValueError("wrong host device proof")
    # Each fresh interpreter must map logical zero to the granted physical device.
    env = dict(os.environ)
    env.pop("ASCEND_RT_VISIBLE_DEVICES", None)
    probe = 'import torch,torch_npu; assert torch.npu.device_count()==1; torch.ones(1,device="npu:0").add_(1); torch.npu.synchronize()'
    masks = (None, str(host["logic"]), "0")
    if a.get("group_container"):
        masks = (str(visible.index(dev)), str(host["logic"]), str(dev))
        probe += (
            '; import ctypes; p=ctypes.c_int(-1); acl=ctypes.CDLL("libascendcl.so"); '
            'rc=acl.aclrtGetPhyDevIdByUserDevId(0,ctypes.byref(p)); '
            f'assert (rc,p.value)==(0,{dev}),(rc,p.value,{dev})'
        )
    attempts = []
    for mask in dict.fromkeys(masks):
        if mask is not None:
            env["ASCEND_RT_VISIBLE_DEVICES"] = mask
        if time.time() >= deadline - 3:
            return 124
        try:
            response = subprocess.run(
                [PYTHON, "-c", probe],
                env=env,
                text=True,
                capture_output=True,
                timeout=min(60, deadline - time.time() - 1),
            )
            attempts.append({"mask": mask, "rc": response.returncode, "error": response.stderr[-700:]})
        except subprocess.TimeoutExpired:
            attempts.append({"mask": mask, "rc": 124, "error": "mapping probe timed out"})
        if attempts[-1]["rc"] == 0:
            break
    write(
        base / f"mapping-{rank}.json",
        dict(
            **host,
            container_physical_nodes=visible,
            rank=rank,
            world=row["ranks"],
            master_port=port + 48,
            observed=time.time(),
            mask_tests=attempts,
        ),
    )
    if attempts[-1]["rc"]:
        raise ValueError("cannot validate isolated npu:0; see rank mapping")
    cmd = [
        PYTHON,
        "-B",
        str(code_dir(root, a) / "r3_window_worker.py"),
        "rank",
        "--manifest",
        str(root / "window.json"),
        "--task",
        row["id"],
        "--release",
        cfg["release"],
        "--objects",
        cfg["objects"],
        "--work-dir",
        str(root),
        "--generation",
        str(a["generation"]),
    ]
    if cfg["deadline"] is not None:
        cmd += ["--deadline-unix", str(deadline - 90)]
    if deadline - 90 <= time.time():
        return 124
    if (base / "pause.json").is_file():
        return 75
    child = subprocess.Popen(cmd, env=env, start_new_session=True)
    pausing = False
    try:
        while child.poll() is None and time.time() < deadline - 1:
            if not pausing and (base / "pause.json").is_file():
                pausing = True
                child.send_signal(signal.SIGTERM)
            time.sleep(0.25)
        if child.poll() is not None:
            return child.returncode
        return 124
    finally:
        if child.poll() is None:
            os.killpg(child.pid, signal.SIGKILL)
            child.wait()


def outer_rank(root, cfg, a, row, rank):
    d = folder(root, row["id"], a["generation"])
    deadline = end_time(cfg)
    name = name_for(cfg, a, rank)
    dev = a["devices"][rank]
    if int(os.environ.get("RUNQ_PHYSICAL_CHIP", "-1")) != dev or os.environ.get("RUNQ_WORLD_SIZE") != "1":
        raise ValueError("account pin did not grant the requested device")
    stopped = False

    def stop(*_):
        nonlocal stopped
        stopped = True

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    raw = command(["/usr/local/sbin/npu-smi", "info", "-m"]).stdout
    match = [
        p
        for line in raw.splitlines()
        if len(p := line.strip().strip("|").split()) >= 4
        and all(v.isdigit() for v in p[:4])
        and int(p[3]) == dev
    ]
    if len(match) != 1:
        raise ValueError("cannot confirm the granted physical ID in the host driver mapping")
    write(
        d / f"host-map-{rank}.json",
        dict(board=int(match[0][0]), chip=int(match[0][1]), logic=int(match[0][2]), physical=dev),
    )
    write(
        d / f"ready-{rank}.json",
        dict(runq_id=os.environ["RUNQ_JOB_ID"], key=name, physical=dev, at=time.time()),
    )
    with (d / f"rank-{rank}.log").open("ab", buffering=0) as log:
        try:
            while not (d / "go.json").is_file():
                if (
                    stopped
                    or (d / "stop.json").exists()
                    or time.time() >= a["gate_deadline"]
                ):
                    return 75
                time.sleep(0.3)
            if stopped or (d / "stop.json").exists() or time.time() >= deadline - 90:
                return 75
            if a.get("group_container") and rank:
                returned = d / "group-return.json"
                while not returned.is_file():
                    if stopped or (d / "stop.json").exists() or time.time() >= deadline:
                        return 75
                    time.sleep(.3)
                return load(returned)["returncode"]
            command(create_args(root, cfg, a, rank, row), timeout=45)
            # Attaching is synchronous, preserving stdout, stderr and the rank exit status.
            stream = subprocess.Popen(docker("start", "--attach", name), stdout=log, stderr=subprocess.STDOUT)
            try:
                while stream.poll() is None:
                    if stopped or (d / "stop.json").exists() or time.time() >= deadline:
                        remove_container(name, cfg)
                        break
                    time.sleep(0.4)
                stream.wait(timeout=10)
                meta = docker_info(name)
                if meta is not None:
                    state = meta["State"]
                    write(
                        d / f"container-{rank}.json",
                        dict(
                            name=name,
                            exit_code=state["ExitCode"],
                            oom_killed=state.get("OOMKilled", False),
                            error=state.get("Error", ""),
                            finished=state.get("FinishedAt"),
                        ),
                    )
                rc = int(meta["State"]["ExitCode"]) if meta else 124
                if a.get("group_container"):
                    write(d / "group-return.json", dict(returncode=rc))
                return rc
            finally:
                if stream.poll() is None:
                    stream.kill()
                    stream.wait()
        finally:
            if not a.get("group_container") or rank == 0:
                remove_container(name, cfg)


def process_cgroups(pid):
    try:
        rows = (Path("/proc") / str(pid) / "cgroup").read_text().splitlines()
    except (FileNotFoundError, PermissionError, ProcessLookupError):
        return None
    return {part for row in rows for part in row.split(":", 2)[-1].split("/") if part}


def container_membership(name, cfg):
    fmt = '{{.Id}} {{.State.Pid}} {{index .Config.Labels "tide.window"}} {{index .Config.Labels "tide.rank"}}'
    try:
        result = command(docker("inspect", "--format", fmt, name), check=False, timeout=8)
    except (OSError, subprocess.TimeoutExpired):
        return None
    parts = result.stdout.split()
    if result.returncode or len(parts) != 4 or parts[2:] != [cfg["window"], name]:
        return None
    cid, pid = parts[:2]
    if not re.fullmatch(r"[a-f0-9]{64}", cid) or not pid.isdigit() or int(pid) <= 0:
        return None
    return {cid, f"docker-{cid}.scope"} & (process_cgroups(pid) or set()) or None


def observations(root, cfg, a, inv):
    """Attribute host driver PIDs by the container's verified cgroup; rootless docker top may be unavailable."""
    samples = []
    containers = {}
    for i, dev in enumerate(a["devices"]):
        name = name_for(cfg, a, 0 if a.get("group_container") else i)
        hw = inv.get(str(dev), {})
        observed = bool(hw) and hw.get("process_table_observed", True)
        if name not in containers:
            containers[name] = container_membership(name, cfg)
        member = containers[name]
        own, other = [], []
        complete = member is not None
        rss = []
        for p in hw.get("processes", []):
            pid = p.get("pid")
            groups = process_cgroups(pid) if type(pid) is int else None
            if member is None or groups is None:
                complete = False
            elif member & groups:
                own.append(p)
                try:
                    pages = (Path("/proc") / str(pid) / "statm").read_text().split()[1]
                    rss.append(int(pages) * os.sysconf("SC_PAGE_SIZE"))
                except (FileNotFoundError, PermissionError, ProcessLookupError, ValueError, IndexError):
                    pass
            else:
                other.append(p)
        samples.append(
            dict(
                rank=i,
                physical_chip=dev,
                process_table_observed=observed,
                container_pids_observed=complete,
                owned_hbm_bytes=sum(p["bytes"] for p in own)
                if own and all(p.get("bytes") is not None for p in own)
                else None,
                used_hbm_bytes=hw.get("used"),
                observed_other_processes=len(other) if observed and (other or complete) else None,
                aicore_percent_chip=hw.get("core"),
                aicpu_percent_chip=hw.get("aicpu_percent_chip"),
                npu_process_rss_bytes=sum(rss) if rss and len(rss) == len(own) else None,
            )
        )
    path = folder(root, a["task"], a["generation"]) / "samples.jsonl"
    with path.open("a") as f:
        f.write(json.dumps({"at": time.time(), "ranks": samples}) + "\n")
    coverage = path.parent / "coverage.json"
    summary = load(coverage) if coverage.exists() else {"ranks": {}, "first": time.time()}
    for r in samples:
        rec = summary["ranks"].setdefault(
            str(r["rank"]),
            dict(physical_chip=r["physical_chip"], samples=0, clean=0, interference=0, unknown=0),
        )
        category = (
            "unknown"
            if r["observed_other_processes"] is None
            else "interference"
            if r["observed_other_processes"]
            else "clean"
            if r["owned_hbm_bytes"] is not None
            else "unknown"
        )
        rec["samples"] += 1
        rec[category] += 1
        if r["owned_hbm_bytes"] is not None:
            rec["peak_hbm_bytes"] = max(rec.get("peak_hbm_bytes", 0), r["owned_hbm_bytes"])
    summary["last"] = time.time()
    write(coverage, summary)
    return samples


def loan_capacity(row, attempt, samples, queue, inv):
    """Only credit an explicitly lent singleton and memory attributable to its own container."""
    if not attempt.get("loan") or len(attempt["devices"]) != 1 or not samples:
        return None
    dev = attempt["devices"][0]
    sample = samples[0]
    hw = inv.get(str(dev), {})
    cap = queue["cards"].get(str(dev), {})
    if (hw.get("health") != "OK" or not sample["process_table_observed"] or not sample["owned_hbm_bytes"]
            or sample["observed_other_processes"] != 0 or cap.get("active_workers") != 1):
        return None
    own = sample["owned_hbm_bytes"]
    physical = hw["total"] - hw["used"] + own
    after_release = cap["available_bytes"] + cap["outstanding_bytes"] + own
    return dict(task=row["id"], generation=attempt["generation"], started=attempt["started"],
                yielding=bool(attempt.get("yield_for")), hbm_mib=min(physical, after_release) // 2**20,
                threads=row["threads_per_rank"], ram_mib=row["ram_mib_per_rank"])


def request_yield(root, attempt, generation, owner):
    if (not attempt.get("loan") or attempt["generation"] != generation
            or attempt["state"] != "running"):
        raise ValueError("yield requires this running loan and its exact generation")
    marker = folder(root, attempt["task"], generation) / "pause.json"
    if not marker.exists():
        write(marker, dict(at=time.time(), task=attempt["task"], generation=generation, yield_for=owner))
    notice = load(marker)
    attempt["yield_for"] = notice.get("yield_for", owner)
    return notice


def yield_receipt(root, row, a, saved):
    from r3_window_worker import existing_state, fingerprint, physical_group

    directory = folder(root, row["id"], a["generation"])
    notice = load(directory / "pause.json")
    generation = root / "jobs" / row["id"] / "generations" / str(a["generation"])
    receipt = dict(requested=notice["at"], released=time.time(), task=row["id"], generation=a["generation"],
                   yield_for=notice.get("yield_for"), devices=a["devices"])
    if saved.get("tokens") is None or saved["tokens"] == a["begin_tokens"]:
        # A stop during preparation hasn't opened the predecessor yet.
        receipt.update(tokens=saved.get("tokens"), resume="previous input")
    else:
        out = generation / "models" / row["binding"] / "out" / row["case"]
        manifest = load(out / "resume.json")
        if (manifest["plan"] != load(generation / "prepared.json")["execution_plan"]
                or manifest["case"] != row["case"] or manifest["tokens"] != saved["tokens"]
                or len(manifest["ranks"]) != row["ranks"]):
            raise ValueError("yielded progress differs from its resume manifest")
        physical_group(manifest["ranks"], row["ranks"], generation=a["generation"])
        for i, part in enumerate(manifest["ranks"]):
            if (part["window_usage"]["task"] != row["id"] or part["tokens"] != saved["tokens"]
                    or part["window_usage"]["end"] != part["tokens"] or not fingerprint(part["state_sha256"])
                    or part["coverage"] != manifest["coverage"]
                    or Path(part["path"]).name != f"g{a['generation']}-t{saved['tokens']}-r{i}.pt"):
                raise ValueError("yielded checkpoint belongs to a different task or position")
        existing_state(manifest, None, row["target_tokens"], local_checkpoint_dir=out / "checkpoints")
        receipt.update(tokens=manifest["tokens"], resume=str((out / "resume.json").relative_to(root)),
                       checkpoint_sha256=[part["sha256"] for part in manifest["ranks"]])
    write(directory / "yielded.json", receipt)
    return receipt


def coprocessor_samples(root, active, inv):
    maps = []
    for a in active:
        for i, physical in enumerate(a["devices"]):
            path = folder(root, a["task"], a["generation"]) / f"host-map-{i}.json"
            if path.exists() and str(physical) in inv:
                maps.append(load(path))

    def usage(m):
        try:
            text = command(
                ["/usr/local/sbin/npu-smi", "info", "-t", "usages", "-i", m["board"], "-c", m["chip"]],
                timeout=5,
            ).stdout
            value = next(
                (
                    v.strip()
                    for line in text.splitlines()
                    if ":" in line
                    for k, v in [line.split(":", 1)]
                    if k.strip() == "Aicpu Usage Rate(%)"
                ),
                "",
            )
            if value.isdigit():
                inv[str(m["physical"])]["aicpu_percent_chip"] = int(value)
        except (OSError, RuntimeError, subprocess.TimeoutExpired):
            pass

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(usage, maps))


def finish_attempt(root, cfg, a, queue, why):
    d = folder(root, a["task"], a["generation"])
    write(d / "stop.json", {"at": time.time(), "reason": why})
    for i in range(len(a["devices"])):
        name = name_for(cfg, a, i)
        row = queue.get(name)
        if row:
            # Use the exact immutable key as well as a fresh receipt, never cancel by device.
            if row["state"] not in END:
                runq("cancel", name)
            write(d / f"runq-{i}.json", runq("show", name))
        remove_container(name, cfg)


def rank_failure(root, row, a, seen):
    base = folder(root, row["id"], a["generation"])
    samples = []
    group_path = base / "group-rank-exits.json"
    group = load(group_path) if group_path.is_file() else {}
    codes = group.get("returncodes", [])
    oom = re.compile(
        r"out of memory|outofmemoryerror|device memory(?: allocation)? exhausted|oom[-_ ]?kill(?:ed)?|memoryerror:",
        re.I,
    )
    for rank, record in enumerate(seen):
        if not record or (record["state"] not in END - {"completed"} and rank not in group.get("first_failed_ranks", [])):
            continue
        log = base / f"rank-{rank}.log"
        sample = dict(
            rank=rank,
            device=a["devices"][rank],
            runq_state=record["state"],
            returncode=record.get("rc"),
            reason=record.get("reason"),
            log=str(log),
        )
        if rank < len(codes):
            sample["group_rank_exit"] = codes[rank]
        if rank in group.get("first_failed_ranks", []):
            sample["first_failed_in_group"] = True
        meta = base / f"container-{rank}.json"
        if meta.is_file() and load(meta).get("oom_killed"):
            sample["oom_evidence"] = "Docker OOMKilled"
        elif log.is_file():
            with log.open("rb") as stream:
                stream.seek(max(0, log.stat().st_size - 65536))
                lines = stream.read().decode("utf-8", errors="replace").splitlines()
            match = next((line for line in reversed(lines) if oom.search(line)), None)
            if match:
                sample["oom_evidence"] = match.strip()[-450:]
            ipc = next((line for line in lines if "ipc open notify failed" in line.lower()), None)
            if ipc:
                sample["hccl_ipc_evidence"] = ipc.strip()[-450:]
        samples.append(sample)
    return samples


def preserve_unaccepted_result(root, name, generation):
    # Retry must run its own workers. A rank can publish an endpoint just
    # before its account wrapper fails. Retain the old receipt alongside
    # its original generation and let the next workers validate its checkpoint.
    result = root / "jobs" / name / "result.json"
    if result.is_file():
        archived = folder(root, name, generation) / ("unaccepted-result-" + sha(result) + ".json")
        os.replace(result, archived)
        for path in (result.parent, archived.parent):
            fd = os.open(path, os.O_DIRECTORY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)


def advance(root, cfg, row, a, jobs, now, fresh_devices):
    d = folder(root, row["id"], a["generation"])
    ids = [name_for(cfg, a, i) for i in range(row["ranks"])]
    seen = [jobs.get(k) for k in ids]
    state = [r["state"] if r else None for r in seen]
    gate = (d / "go.json").is_file()
    if gate and all(s == "completed" for s in state):
        result = root / "jobs" / row["id"] / "result.json"
        progress = result.parent / "progress.json"
        if not result.is_file() and progress.is_file():
            saved = load(progress)
            if saved.get("generation") == a["generation"] and saved.get("state") == "paused":
                if a.get("loan") and (d / "pause.json").is_file() and load(d / "pause.json").get("yield_for"):
                    try:
                        a["last_yield"] = yield_receipt(root, row, a, saved)
                    except (OSError, ValueError, KeyError, TypeError) as error:
                        why = f"checkpoint validation after yield: {error}"
                        finish_attempt(root, cfg, a, jobs, why)
                        a.update(state="failed", finished=now, reason=why)
                        return
                finish_attempt(root, cfg, a, jobs, "checkpoint saved before pause")
                a.update(
                    state="retry", finished=now, after=cfg["deadline"] if now >= end_time(cfg) - 90 else now
                )
                return
        if result.is_file():
            from r3_window_worker import validate_result

            try:
                record = validate_result(root, row, Path(cfg["release"]), check_bodies=False)
                if record["run_generation"] != a["generation"]:
                    raise ValueError("different worker generation")
            except (ValueError, TypeError, KeyError, OSError) as exc:
                a["reason"] = str(exc)
            else:
                for i, k in enumerate(ids):
                    write(d / f"runq-{i}.json", runq("show", k))
                a.update(state="accepted", finished=now, result_sha256=sha(result))
                return
        why = a.get("reason", "worker returned without an accepted task result")
        finish_attempt(root, cfg, a, jobs, why)
        a.update(state="failed", finished=now, reason=why)
        return
    bad = any(s in END - {"completed"} for s in state)
    if bad or (not gate and now >= a["gate_deadline"]):
        why = "rank failure" if gate else "could not grant the whole group before its start window"
        if gate:
            a["rank_failures"] = rank_failure(root, row, a, seen)
            if any("oom_evidence" in v for v in a["rank_failures"]):
                why = "out of memory"
            elif any("hccl_ipc_evidence" in v for v in a["rank_failures"]):
                why = "HCCL IPC notification failed"
            write(d / "failure.json", dict(reason=why, ranks=a["rank_failures"], at=now))
        finish_attempt(root, cfg, a, jobs, why)
        a.update(state="failed" if gate else "retry", reason=why, finished=now, after=now + 20)
        return
    if gate:
        a["state"] = "running"
        return
    for i, r in enumerate(seen):
        if r is None:
            if now >= a["gate_deadline"]:
                return
            runq(*submit_args(root, cfg, row, a, i, time.time()))
            # If interrupted before this receipt the next pass discovers the same key.
    if not all(s == "running" for s in state):
        return
    for i, key in enumerate(ids):
        item = d / f"ready-{i}.json"
        if not item.is_file():
            return
        v = load(item)
        if v["physical"] != a["devices"][i] or v["key"] != key or int(v["runq_id"]) != seen[i]["id"]:
            raise ValueError("rank barrier identity mismatch " + key)
    sample = fresh_devices()
    grant = {}
    for dev in a["devices"]:
        chip = sample.get(str(dev), {})
        free = (chip.get("total", 0) - chip.get("used", 0)) // 2**20
        grant[str(dev)] = dict(
            health=chip.get("health"),
            observed=bool(chip) and chip.get("process_table_observed", True),
            processes=len(chip.get("processes", [])),
            remaining_hbm_mib=free,
        )
    write(d / "admission.json", dict(at=time.time(), ranks=grant, requested_hbm_mib=row["hbm_mib_per_rank"]))
    if any(
        v["health"] != "OK"
        or not v["observed"]
        or v["processes"]
        or v["remaining_hbm_mib"] < row["hbm_mib_per_rank"]
        for v in grant.values()
    ):
        why = "device occupancy or HBM headroom changed before group start"
        finish_attempt(root, cfg, a, jobs, why)
        a.update(state="retry", reason=why, finished=now, after=now + 20)
        return
    write(d / "go.json", {"at": now, "account_ids": [r["id"] for r in seen], "devices": a["devices"]})
    a.update(state="running", started=now)


def enabled(cfg, r):
    return (
        not r["optional"]
        or r.get("tier", "upgrade") == "upgrade"
        and cfg["include_optional"]
        or r["id"] in cfg.get("enabled_tasks", [])
    )


def lend(root, peer):
    """Dedicate the peer's selected devices until its frozen window reaches a terminal state."""
    peer = peer.expanduser().resolve(strict=True)
    with locked(root):
        cfg = load(root / "window-state.json")
        other = load(peer / "window-state.json")
        if (peer == root or not set(other["devices"]) < set(cfg["devices"])
                or sha(peer / "window.json") != other["plan_sha256"]):
            raise ValueError("the receiving window must have a frozen plan on a subset of these devices")
        record = dict(root=str(peer), window=other["window"], plan=other["plan_sha256"], devices=other["devices"])
        if cfg.get("peer_window") and cfg["peer_window"] != record and lent_devices(cfg):
            raise ValueError("another validation window already holds a reservation")
        cfg["peer_window"] = record
        write(root / "window-state.json", cfg)
    return record


def lent_devices(cfg):
    peer = cfg.get("peer_window")
    if not peer:
        return set()
    root = Path(peer["root"])
    if not (root / "window-state.json").is_file() or not (root / "controller.json").is_file():
        return set()
    other = load(root / "window-state.json")
    if other["window"] != peer["window"] or other["plan_sha256"] != peer["plan"]:
        return set()
    if load(root / "controller.json")["state"] in {"completed", "blocked", "paused", "expired", "idle"}:
        return set()
    return set(peer["devices"])


def peer_victims(cfg, lent, free, borrowers, threads, ram, now):
    peer = Path(cfg["peer_window"]["root"])
    ready = ready_rows(matrix(peer / "window.json"), load(peer / "controller.json")["tasks"], now)
    if not ready or not borrowers:
        return {}
    planner = backfill_planner(cfg.get("backfill_planner") or installed_planner())
    offer = planner.select_group(
        [resource_request(row) for row in ready], {d:v for d,v in free.items() if d in lent},
        {d:v for d,v in borrowers.items() if d in lent}, threads, ram / 2**20,
    )
    return offer["victims"] if offer else {}


def cycle(root, *, read_queue=runq):
    cfg = load(root / "window-state.json")
    deadline = end_time(cfg)
    rows = matrix(root / "window.json")
    rec = load(root / "controller.json")
    tasks = rec["tasks"]
    now = time.time()
    queue = read_queue("status")
    jobs = {r["job_key"]: r for r in queue["jobs"]}

    @lru_cache(maxsize=1)
    def fresh_devices():
        return read_queue("devices")["cards"]

    done = cfg.get("paused") or now >= deadline
    active = [(n, a) for n, a in tasks.items() if a["state"] in ("reserving", "running")]
    if done:
        remaining = False
        for n, a in active:
            d = folder(root, n, a["generation"])
            if a["state"] == "running" and not (d / "pause.json").is_file():
                write(d / "pause.json", {"at": now})
            state = [jobs.get(name_for(cfg, a, i), {}).get("state") for i in range(len(a["devices"]))]
            if (
                a["state"] == "running"
                and now < min(deadline, cfg.get("pause_until", 0))
                and any(s not in END for s in state)
            ):
                remaining = True
                continue
            if (
                a["state"] == "running"
                and all(s == "completed" for s in state)
                and (root / "jobs" / n / "result.json").is_file()
            ):
                advance(root, cfg, rows[n], a, jobs, now, fresh_devices)
                continue
            why = "window closed"
            seen = [jobs.get(name_for(cfg, a, i)) for i in range(len(a["devices"]))]
            failures = rank_failure(root, rows[n], a, seen) if a["state"] == "running" else []
            if failures:
                a["rank_failures"] = failures
            if any("oom_evidence" in v for v in failures):
                why = "out of memory"
            finish_attempt(root, cfg, a, jobs, why)
            a.update(state="failed" if why == "out of memory" else "retry", reason=why, finished=now)
        if remaining:
            rec.update(state="pausing", observed=now)
            write(root / "controller.json", rec)
            return True
        rec.update(state="expired" if now >= deadline else "paused", observed=now)
        write(root / "controller.json", rec)
        return False
    for n, a in active:
        advance(root, cfg, rows[n], a, jobs, now, fresh_devices)
    active = [a for a in tasks.values() if a["state"] in ("reserving", "running")]
    selected = {n: r for n, r in rows.items() if enabled(cfg, r)}
    failed = failed_dependencies(rows, tasks)
    waiting = [n for n in selected if tasks.get(n, {}).get("state", "pending") in ("pending", "retry")]
    pending = [n for n in waiting if n not in failed]
    can_submit = bool(pending) and now < deadline - 90
    if can_submit or active:
        # One host-wide sample covers all current attempts and candidate admissions.
        stamp = rec.get("last_device_sample", 0)
        if now - stamp >= 15:
            inv = fresh_devices()
            rec["last_device_sample"] = now
            if now - rec.get("last_utilization_sample", 0) >= 60:
                coprocessor_samples(root, active, inv)
                rec["last_utilization_sample"] = now
            borrowers = {}
            for a in active:
                if a["state"] == "running":
                    samples = observations(root, cfg, a, inv)
                    loan = loan_capacity(rows[a["task"]], a, samples, queue, inv)
                    if loan is not None:
                        borrowers[a["devices"][0]] = loan
            if can_submit:
                occupied = {d for a in active for d in a["devices"]}
                free_t = queue["available_threads"]
                free_r = queue["available_ram_bytes"]
                budget = queue["limits"].get("ram")
                if budget is not None:
                    free_r = min(free_r, budget - queue["committed_ram_bytes"])
                for attempt in active:
                    prior = rows[attempt["task"]]
                    for rank in range(len(attempt["devices"])):
                        if jobs.get(name_for(cfg, attempt, rank), {}).get("state") not in {
                            "running",
                            "starting",
                            "reserved",
                        }:
                            free_t -= prior["threads_per_rank"]
                            free_r -= prior["ram_mib_per_rank"] * 2**20
                free, rec["inventory"] = inventory_snapshot(cfg, inv, queue, occupied, free_t, free_r, now)
                lent = lent_devices(cfg)
                if lent:
                    # Only checkpoint-recall loans owned by this controller. Other running work finishes normally.
                    for victim, g in peer_victims(cfg, lent, free, borrowers, free_t, free_r, now).items():
                        request_yield(root, tasks[victim], g, cfg["peer_window"]["window"])
                    for dev in lent:
                        free.pop(dev, None)
                        borrowers.pop(dev, None)
                        rec["inventory"]["devices"][str(dev)]["state"] = "reserved for validation window"
                elif cfg.get("peer_window"):
                    del cfg["peer_window"]
                    write(root / "window-state.json", cfg)
                choices, loans, holds, recall = loan_schedule(
                    selected, tasks, free, rec["inventory"]["devices"], running_finishes(root, rows, active, now),
                    borrowers, free_t, free_r, now, cfg.get("backfill_min_seconds"), rec.get("recall"),
                    cfg.get("backfill_planner"), rec.get("holds"),
                )
                if lent:
                    choices = [(n, ds) for n, ds in choices if lent.isdisjoint(ds)]
                    holds = {d:h for d,h in holds.items() if int(d) not in lent}
                    if recall and not lent.isdisjoint(recall["devices"]):
                        recall = None
                rec["holds"] = holds
                rec["recall"] = recall
                if recall:
                    # Durable intent precedes all per-attempt notifications. A restarted controller replays it.
                    write(root / "controller.json", rec)
                    for victim, gen in recall["victims"].items():
                        attempt = tasks[victim]
                        if attempt["state"] == "running" and attempt["generation"] == gen:
                            request_yield(root, attempt, gen, recall["task"])
                for name, devs in choices:
                    row = rows[name]
                    g = tasks.get(name, {}).get("generation", 0) + 1
                    if g > 1:
                        preserve_unaccepted_result(root, name, g - 1)
                    used = {a["port"] for a in active}
                    offset = int(cfg["window"], 16) % 640
                    port = next(
                        12000 + 64 * ((offset + i) % 640)
                        for i in range(640)
                        if 12000 + 64 * ((offset + i) % 640) not in used
                    )
                    a = dict(
                        task=name,
                        generation=g,
                        devices=devs,
                        port=port,
                        created=now,
                        state="reserving",
                        gate_deadline=min(now + BARRIER_TIMEOUT, deadline - 90),
                    )
                    if cfg.get("launcher_revision"):
                        a["launcher_revision"] = cfg["launcher_revision"]
                    if row["ranks"] > 1:
                        a["group_container"] = True
                    if name in loans:
                        a["loan"] = loans[name]
                    if tasks.get(name, {}).get("last_yield"):
                        a["last_yield"] = tasks[name]["last_yield"]
                    progress = root / "jobs" / name / "progress.json"
                    a["begin_tokens"] = (
                        load(progress).get("tokens", row["start_tokens"])
                        if progress.is_file()
                        else row["start_tokens"]
                    )
                    d = folder(root, name, g)
                    d.mkdir(mode=0o700, parents=True, exist_ok=True)
                    write(d / "attempt.json", a)
                    tasks[name] = a
                    active.append(a)
        rec["state"] = "running"
        keep = True
        if not active and can_submit and rec.get("inventory"):
            ready = [
                selected[n] for n in pending
                if all(tasks.get(parent, {}).get("state") == "accepted" for parent in prerequisites(selected[n]))
            ]
            if ready and not any(group_can_fit(row, rec["inventory"]["devices"]) for row in ready):
                rec["state"] = "blocked"
                keep = False
    else:
        if all(tasks.get(n, {}).get("state") == "accepted" for n in selected):
            rec["state"] = "completed"
        else:
            rec["state"] = "idle" if pending else "blocked"
        keep = False
    rec["observed"] = now
    write(root / "controller.json", rec)
    return keep


def supervise(root):
    while True:
        with locked(root):
            if not cycle(root):
                return
            rec = load(root / "controller.json")
        # A partial group needs its short barrier soon. Training and capacity
        # waiting need only one account-wide status read per observation period.
        delay = (
            2
            if any(v["state"] == "reserving" for v in rec["tasks"].values()) or rec["state"] == "pausing"
            else 12
        )
        time.sleep(delay)


def terminate(root, reason):
    with locked(root):
        cfg = load(root / "window-state.json")
        deadline = end_time(cfg)
        if reason == "expired":
            if cfg["deadline"] is None or time.time() < math.floor(deadline):
                raise ValueError("no explicit deadline has elapsed")
            if load(root / "controller.json")["state"] in ("completed", "blocked"):
                return status(root)
        cfg.update(
            paused=True,
            expired=reason == "expired" or time.time() >= deadline,
            pause_until=min(deadline, time.time() + 45),
        )
        write(root / "window-state.json", cfg)
        # No controller or data service need be alive for release of the original account jobs.
        more = cycle(root)
    while more:
        time.sleep(1)
        with locked(root):
            if not load(root / "window-state.json")["paused"]:
                break
            more = cycle(root)
    return status(root)


def select(root, operation, value):
    with locked(root):
        cfg = load(root / "window-state.json")
        rows = matrix(root / "window.json")
        if time.time() >= end_time(cfg):
            raise ValueError("the explicitly configured time limit has elapsed")
        if operation == "optional":
            cfg["include_optional"] = value == "on"
        elif operation == "backfill":
            seconds = None if value == "off" else float(value) * 60
            if seconds is not None and (not math.isfinite(seconds) or seconds < 0):
                raise ValueError("backfill requires a nonnegative number of minutes or off")
            if seconds is not None and not cfg.get("backfill_planner"):
                cfg["backfill_planner"] = installed_planner()
            cfg["backfill_min_seconds"] = seconds
        elif operation == "anchor":
            if value not in rows or rows[value].get("tier") != "anchor":
                raise ValueError("choose one anchor task ID from the frozen matrix")
            selected = set(cfg.get("enabled_tasks", []))
            stack = [value]
            while stack:
                n = stack.pop()
                if n not in selected:
                    selected.add(n)
                    stack.extend(prerequisites(rows[n]))
            cfg["enabled_tasks"] = sorted(selected)
        else:
            rec = load(root / "controller.json")
            if value not in rec["tasks"] or rec["tasks"][value]["state"] != "failed":
                raise ValueError("retry accepts a failed task ID")
            rec["tasks"][value]["state"] = "retry"
            write(root / "controller.json", rec)
        write(root / "window-state.json", cfg)
    if not cfg["paused"]:
        service(root, cfg)
    return status(root)


def status(root):
    cfg = load(root / "window-state.json")
    rec = load(root / "controller.json")
    rows = matrix(root / "window.json")
    now = time.time()
    tasks = {}
    counts = Counter()
    remaining_chip_seconds = 0
    revised_chip_seconds = 0
    rates = {}
    blocked = failed_dependencies(rows, rec["tasks"])
    inventory = rec.get("inventory")
    for n, a in rec["tasks"].items():
        if a["state"] != "accepted":
            continue
        path = root / "jobs" / n / "result.json"
        if not path.is_file():
            continue
        result = load(path)
        measure = result["measurements"]
        r = rows[n]
        shape = (r["model"], r["batch"], r["ranks"])
        if timing_placement(root, r, a)["status"] == "sampled_exclusive":
            rates.setdefault(shape, []).append(measure["train_tps"])
    for n, r in rows.items():
        a = rec["tasks"].get(n, {})
        state = a.get("state", "pending")
        if state in ("pending", "retry"):
            if not enabled(cfg, r):
                state = "disabled"
            elif n in blocked:
                state = "blocked"
        obs = {
            k: a.get(k)
            for k in ("generation", "devices", "started", "finished", "reason", "rank_failures",
                      "loan", "yield_for", "last_yield")
            if k in a
        }
        if state in ("pending", "retry", "blocked"):
            obs["admission"] = admission_reason(r, rec["tasks"], blocked, inventory)
        if a.get("generation"):
            d = folder(root, n, a["generation"])
            obs["evidence"] = str(d)
            if (d / "coverage.json").is_file():
                obs["rank_sampling"] = load(d / "coverage.json")
        result = root / "jobs" / n / "result.json"
        if result.is_file():
            record = load(result)
            obs.update(measurements=record.get("measurements", {}), endpoint_tokens=record.get("tokens"))
        elif state == "accepted":
            obs["receipt_error"] = "accepted result file is no longer present"
        progress = root / "jobs" / n / "progress.json"
        tokens = r["start_tokens"]
        if progress.is_file():
            obs["progress"] = load(progress)
            tokens = max(tokens, min(r["target_tokens"], obs["progress"].get("tokens", tokens)))
        elapsed = max(0, (a.get("finished") or now) - a["started"]) if a.get("started") else 0
        speed = r.get("train_tps")
        basis = "frozen estimate"
        matched = rates.get((r["model"], r["batch"], r["ranks"]))
        if matched:
            speed = median(matched)
            basis = "measured same model/batch/ranks"
        delta = tokens - a.get("begin_tokens", r["start_tokens"])
        if (
            state == "running"
            and elapsed > 0
            and delta > 0
            and obs.get("progress", {}).get("generation") == a["generation"]
        ):
            speed = delta / elapsed
            basis = "live tokens per elapsed wall second"
        estimate = r["expected_seconds"]
        if speed:
            estimate = (r["target_tokens"] - tokens) / speed + (
                r["eval_tokens"] / r["eval_tps"] if r.get("eval_tps") else 0
            )
        if state == "running":
            progress = obs.get("progress", {})
            if progress.get("generation") != a["generation"]:
                obs["phase"] = "starting"
            elif progress.get("state") == "completed":
                obs["phase"] = "awaiting_account_receipts"
                estimate = 0
            elif tokens < r["target_tokens"]:
                obs["phase"] = "training"
            else:
                obs["phase"] = "evaluation_or_finalization"
                estimate = max(0, estimate - max(0, now - progress.get("at", now)))
        if state in ("pending", "retry", "reserving", "running"):
            remaining_chip_seconds += r["expected_seconds"] * r["ranks"]
            revised_chip_seconds += estimate * r["ranks"]
            obs.update(est_remaining_seconds=round(estimate), est_basis=basis, train_tokens_per_second=speed)
        obs.update(
            state=state,
            tier=r.get("tier", "primary"),
            elapsed_wall_seconds=round(elapsed),
            planned_seconds=r["expected_seconds"],
        )
        tasks[n] = obs
        counts[state] += 1
    remaining = max(0, cfg["deadline"] - now) / 3600 if cfg["deadline"] is not None else None
    return dict(
        window=cfg["window"],
        state=rec["state"],
        observed=rec["observed"],
        started=cfg["started"],
        elapsed_hours=round(max(0, now - cfg["started"]) / 3600, 3),
        deadline=cfg["deadline"],
        max_hours=cfg["max_hours"],
        remaining_window_hours=round(remaining, 3) if remaining is not None else None,
        devices=cfg["devices"],
        counts=dict(counts),
        remaining_planned_chip_hours=round(remaining_chip_seconds / 3600, 3),
        revised_chip_hours=round(revised_chip_seconds / 3600, 3),
        remaining_window_chip_hours=round(remaining * len(cfg["devices"]), 3) if remaining is not None else None,
        review_after=cfg["review_after"],
        include_optional=cfg["include_optional"],
        enabled_anchors=[n for n in cfg.get("enabled_tasks", []) if rows[n].get("tier") == "anchor"],
        inventory=inventory,
        peer_window=cfg.get("peer_window") if lent_devices(cfg) else None,
        backfill=dict(min_seconds=cfg.get("backfill_min_seconds"), planner=cfg.get("backfill_planner"), holds=rec.get("holds", {}),
                      recall=rec.get("recall"),
                      borrowers={name: a["devices"] for name, a in rec["tasks"].items()
                                 if a.get("loan") and a["state"] in ("running", "reserving")}),
        tasks=tasks,
    )


def cli():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="op", required=True)
    for name in (
        "start",
        "plan",
        "status",
        "stop",
        "optional",
        "backfill",
        "yield",
        "anchor",
        "retry",
        "upgrade-launcher",
        "lend",
        "_serve",
        "_expire",
        "_rank",
        "_inside",
        "_group",
    ):
        q = sub.add_parser(name)
        q.add_argument("--run-dir", type=Path, required=True)
        if name in ("start", "plan"):
            q.add_argument("--plan", type=Path, required=True)
            q.add_argument("--release", type=Path, required=True)
            q.add_argument("--objects", type=Path, required=True)
            q.add_argument("--devices", required=True)
            q.add_argument("--max-hours", type=float, help="optional hard limit measured from the first start")
            q.add_argument(
                "--include-optional",
                action="store_true",
                help="include upgrade rows; anchors opt in individually",
            )
        if name in ("_rank", "_inside", "_group"):
            q.add_argument("--task", required=True)
            q.add_argument("--generation", type=int, required=True)
            q.add_argument("--rank", type=int, required=True)
        if name == "lend":
            q.add_argument("--peer", type=Path, required=True)
        if name == "optional":
            q.add_argument("value", choices=("on", "off"))
        elif name in ("anchor", "retry"):
            q.add_argument("value")
        elif name == "backfill":
            q.add_argument("value", metavar="MINUTES|off")
        elif name == "yield":
            q.add_argument("task")
            q.add_argument("--generation", type=int, required=True)
    return p


def main():
    a = cli().parse_args()
    root = a.run_dir.expanduser().resolve()
    if a.op in ("start", "plan"):
        return start(a, dry=a.op == "plan")
    if a.op == "status":
        return status(root)
    if a.op == "lend":
        return lend(root, a.peer)
    if a.op == "upgrade-launcher":
        return upgrade_launcher(root)
    if a.op in ("stop", "_expire"):
        return terminate(root, "expired" if a.op == "_expire" else "paused")
    if a.op in ("optional", "anchor", "retry", "backfill"):
        return select(root, a.op, a.value)
    if a.op == "yield":
        with locked(root):
            rec = load(root / "controller.json")
            attempt = rec["tasks"].get(a.task)
            if not attempt:
                raise ValueError("unknown running loan")
            notice = request_yield(root, attempt, a.generation, "operator")
            write(root / "controller.json", rec)
            return notice
    if a.op == "_serve":
        return supervise(root)
    cfg = load(root / "window-state.json")
    rows = matrix(root / "window.json")
    attempt = load(folder(root, a.task, a.generation) / "attempt.json")
    if (
        cfg["paused"]
        or time.time() >= end_time(cfg)
        or (folder(root, a.task, a.generation) / "stop.json").exists()
    ):
        return 124
    if (attempt["task"], attempt["generation"]) != (a.task, a.generation) or not 0 <= a.rank < len(
        attempt["devices"]
    ):
        raise ValueError("invalid rank ticket")
    if a.op == "_group":
        if not attempt.get("group_container") or a.rank != 0:
            raise ValueError("invalid group leader ticket")
        return container_group(root, cfg, attempt, rows[a.task])
    return (outer_rank if a.op == "_rank" else container_rank)(root, cfg, attempt, rows[a.task], a.rank)


if __name__ == "__main__":
    try:
        result = main()
        if isinstance(result, dict):
            print(json.dumps(result, ensure_ascii=False, indent=2))
        elif result is not None:
            sys.exit(result)
    except (ValueError, RuntimeError, OSError, subprocess.SubprocessError) as e:
        print(str(e), file=sys.stderr)
        sys.exit(1)
