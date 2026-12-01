"""Resource-aware frontend to the frozen, allocation-private runq."""

from collections import Counter
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time

from .assets import read, sha
from .execution import Execution
from .ledger import bind, key, preserve, publish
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
            _, previous, owner = ledger.inspect(name)
            terminal = previous and previous["status"] in ("completed", "blocked")
            if not terminal and (not owner or ledger.static or ledger.expired(owner["owner"])):
                # Leave local slots open for this group. A newly arrived free instance can still claim it.
                return None
    return None


class Queue:
    def __init__(self, release, local, env, deadline, log):
        self.shared = local / "cluster" / "private"
        self.root = local / "wal"
        self.env = {
            **os.environ,
            **env,
            "RUNQ_EXECUTOR": "container",
            "RUNQ_HOME": str(self.root),
            "PYTHONDONTWRITEBYTECODE": "1",
        }
        self.next_sample = 0.0
        self.observed_cards = {}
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
                "--deadline-unix",
                str(deadline),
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
            self.next_sample = time.monotonic() + 8
        return {**r, "cards": self.observed_cards}

    def submit(self, w, claim, commands, boards, active, folder):
        occupied = {x["port"] for x in active}
        port = next(i for i in range(4000, 64000, 64) if i not in occupied)
        keys = []
        try:
            for i, (cmd, b) in enumerate(zip(commands, boards)):
                tag = claim.token + "-r" + str(i)
                args = [
                    "--key",
                    tag,
                    "--worker",
                    "0",
                    "--target",
                    "cpu" if b == "cpu" else "npu:" + b,
                    "--backend",
                    w["backend"],
                    "--threads",
                    str(w["threads"]),
                    "--ram-mib",
                    str(w["ram_mib"]),
                    "--priority",
                    str(-int(w["order"])),
                ]
                if b != "cpu":
                    args += ["--hbm-mib", str(w["hbm_mib"]), "--reserve-chip"]
                for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
                    args += ["--env", f"{var}={w['threads']}"]
                if len(commands) > 1:
                    args += [
                        "--env",
                        f"HCCL_NPU_SOCKET_PORT_RANGE={port}-{port + 23}",
                        "--env",
                        f"HCCL_HOST_SOCKET_PORT_RANGE={port + 24}-{port + 47}",
                    ]
                args += ["--cwd", str(folder)]
                for name in ("TIDE_EFS_ALLOCATION", "MAFLOW_RUN", "MAFLOW_WORK", "TIDE_EFS_STATIC"):
                    args += ["--env", name + "=" + self.env[name]]
                keys.append(tag)  # A timed-out submit may already have reached the private queue.
                self.call(
                    "submit",
                    *args,
                    "--",
                    "/bin/bash",
                    "-c",
                    'log=$1; shift; exec "$@" >>"$log" 2>&1',
                    "tide-worker",
                    str(folder / f"rank-{i}.log"),
                    *cmd,
                )
        except Exception:
            for k in keys:
                try:
                    self.call("cancel", k)
                except (OSError, RuntimeError, subprocess.SubprocessError) as error:
                    print(f"cancel {k}: {error}", file=sys.stderr, flush=True)
            raise
        return dict(keys=keys, port=port, boards=boards, work=w, claim=claim)

    def states(self, x):
        states = []
        for k in x["keys"]:
            p = self.shared / ".runq-cluster/receipts" / (key(k) + ".json")
            states.append(read(p)["state"] if p.is_file() else "queued")
        return states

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


def fail_attempt(engine, ledger, claim, previous, failures, error):
    reason = str(error)
    try:
        recovery = engine.recovery(claim) or previous
    except (OSError, KeyError, ValueError, TypeError) as snapshot_error:
        recovery = previous
        reason += f" (checkpoint: {snapshot_error})"
    failures += 1
    ledger.decide(claim, "blocked" if failures >= 2 else "retry", reason=reason,
                  recovery=recovery, failures=failures)
    print(f"{claim.task} generation {claim.generation}: {reason}", file=sys.stderr, flush=True)


def serve(args, study, objects, checkpoints, manifest, assigned):
    ledger = study.ledger
    require(
        observed_runtime() == migration.TARGET,
        "start with the frozen ARM64 training image: " + str(observed_runtime()),
    )
    end = study.data["deadline"]
    require(time.time() < end, "scientific deadline has expired")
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
    last_sample = {}
    exit_reason = "stopped"
    try:
        with tempfile.TemporaryDirectory(prefix="tide-efs-") as tmp, (logdir / "runq.log").open("ab") as log:
            local = Path(tmp)
            platform = os.environ.get("MA_JOB_ID") or os.environ.get("BATCH_JOB_ID") or socket.gethostname()
            site = args.site
            alloc = dict(
                kind="efs",
                name=f"{platform}-{ledger.owner}",
                host=socket.gethostname(),
                site=site,
                image_digest_source="frozen_release",
                image=migration.EFS_IMAGE,
                image_digest=migration.IMAGE_DIGEST,
                release=manifest["release"],
            )
            bind(local / "allocation.json", alloc)
            bind(local / "runq-project.json", dict(deadline=end))
            env = {
                "MAFLOW_RUN": alloc["name"],
                "MAFLOW_WORK": tmp,
                "TIDE_EFS_ALLOCATION": str(local / "allocation.json"),
                "TIDE_EFS_STATIC": str(int(ledger.static)),
            }
            bind(logdir / "allocation.json", alloc, not ledger.static)
            engine = Execution(study, objects, checkpoints, local / "cache")
            q = Queue(study.release, local, env, end, log)
            last_work = time.monotonic()
            next_frontier = 0.0
            next_status = 0.0
            candidates = []
            try:
                while not stopping.is_set() and time.time() < end:
                    report = q.report()
                    if not report:
                        stopping.wait(0.5)
                        continue
                    if time.monotonic() >= next_status:
                        chips = [v for board in report["cards"].values() for v in board["chips"].values()
                                 if v["health"] == "OK"]
                        last_sample = dict(healthy_chips=len(chips), threads=report["capacity"]["threads"],
                                           memory_headroom=report["capacity"].get("memory_headroom"),
                                           free_hbm_bytes_per_chip=sorted(v["total"] - v["used"] for v in chips))
                        publish(logdir / "status.json", dict(state="running", at=time.time(), **last_sample), replace=True)
                        next_status = time.monotonic() + 60
                    completed = []
                    for name, x in active.items():
                        w, c = x["work"], x["claim"]
                        states = q.states(x)
                        if (ledger.files(name, c.generation) / "decision.json").is_file():
                            for k, st in zip(x["keys"], states):
                                if st not in END:
                                    q.call("cancel", k)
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
                            if ledger.decide(c, "completed", product=product):
                                bind(
                                    study.results / "accepted" / (key(name) + ".json"),
                                    dict(task=name, generation=c.generation, product=product),
                                    not ledger.static,
                                )
                        except (OSError, ValueError, KeyError, TypeError) as exc:
                            fail_attempt(engine, ledger, c, x["recovery"], x["failures"], exc)
                        completed.append(name)
                    for n in completed:
                        del active[n]
                    selected = {study.task_model(args.task)} if args.task else assigned
                    if assigned is not None and selected is not None:
                        selected = assigned & selected
                    if completed or time.monotonic() >= next_frontier:
                        candidates = study.ready(selected)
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
                    draining = finished or (ledger.state / "drain").is_file()
                    if draining and not active:
                        exit_reason = "final" if finished else "drained"
                        break
                    if not draining:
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
                                active[name] = {**x, "recovery": recovery, "failures": failures}
                            except Exception as exc:
                                fail_attempt(engine, ledger, c, recovery, failures, exc)
                                next_frontier = 0.0
                                continue
                            print(
                                json.dumps(dict(claim=name, generation=c.generation, boards=boards)), flush=True
                            )
                            last_work = time.monotonic()
                    if active:
                        last_work = time.monotonic()
                    if not active and args.idle_exit and time.monotonic() - last_work >= args.idle_exit:
                        exit_reason = "idle_no_admissible_task"
                        break
                    stopping.wait(1 if active or ready else 5)
            finally:
                q.close()
                for x in active.values():
                    c = x["claim"]
                    if not (ledger.files(c.task, c.generation) / "decision.json").exists():
                        ledger.close_with_snapshot(c, "released", engine.recovery, x, "allocation stopped")
            if args.task and args.task in study.blocked:
                raise RuntimeError(study.blocked[args.task])
    except Exception as error:
        exit_reason = f"error: {error}"
        raise
    finally:
        beat_stop.set()
        heartbeat.join(timeout=3)
        if exit_reason == "stopped" and time.time() >= end:
            exit_reason = "deadline"
        publish(logdir / "status.json", dict(state="stopped", reason=exit_reason, at=time.time(), **last_sample), replace=True)
