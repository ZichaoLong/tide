#!/usr/bin/env python3
"""Exercise the shipped mount writer, per-allocation runq and rank entry for a wall-clock budget."""
import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import random
import shutil
import signal
import subprocess
import sys
import time
import traceback
import zipfile

from r4_soak_rank import expected

SCRIPT = Path(__file__).resolve()
CASES = ("ready", "compute", "upload")


def io_options(cfg):
    """Mirror the R4 entry point, including its legacy queue for late 004-006 receipts."""
    return dict(checkpoint_slots=32, checkpoint_workers=16) if cfg["revision"] >= 7 else {}


def relays(cfg):
    return cfg["revision"] >= 9 and cfg["seconds"] >= 3600 and cfg["floor"] >= 5


def read(path, default=None):
    try:
        return json.loads(path.read_bytes())
    except FileNotFoundError:
        return default


def write(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, sort_keys=True) + "\n")
    tmp.replace(path)


class DrainWatch:
    """Only newly accepted tasks extend the no-progress window for this frozen finite batch."""

    def __init__(self, seconds):
        self.window = max(300, min(1200, seconds * .18))
        self.accepted = -1
        self.last_progress = None

    def check(self, now, counts):
        accepted = counts["accepted"]
        if accepted > self.accepted:
            self.accepted = accepted
            self.last_progress = now
        if now - self.last_progress >= self.window:
            raise TimeoutError(f"no new acceptance for {self.window:.0f}s during drain, "
                               f"counts={dict(counts)}; check I/O mailboxes")


def io_mailboxes(state):
    return {name: sum(1 for _ in (state / "authority/io" / name).glob("*.json"))
            for name in ("permits", "pending", "uploaded", "answers", "handover")}


def unpack(program, root):
    runtime = root / "runtime"
    with zipfile.ZipFile(program) as bundle:
        identity = json.loads(bundle.read("site-release.json"))
        for key, record in identity["files"].items():
            if not key.startswith("runq/"):
                continue
            path = runtime / key.removeprefix("runq/")
            path.parent.mkdir(parents=True, exist_ok=True)
            data = bundle.read("payload/" + key)
            if hashlib.sha256(data).hexdigest() != record["sha256"]:
                raise ValueError(f"release member checksum mismatch {key}")
            path.write_bytes(data)
            path.chmod(record["mode"])
    return dict(revision=identity["revision"], runq=identity["runq"],
                program_sha256=hashlib.sha256(program.read_bytes()).hexdigest())


def coordinator(root):
    from runqlib import container, work_checkpoint_mail, work_controller, work_ledger, work_poll, work_view
    from runqlib.container import token
    from runqlib.work_authority import Authority, singleton
    from runqlib.work_ledger import Journal

    cfg = read(root / "config.json")
    original_read = work_poll.ReportPoller.read
    original_ready = work_poll.ReadyReads.inspect
    original_json = work_checkpoint_mail.read_json
    state = root / "state"
    def metadata(path):
        # The fast workers use the same release without this slow-side transport fixture.
        if cfg["seconds"] >= 3600 and state in Path(path).parents:
            time.sleep(.095 if int(time.monotonic()) % 180 < 20 else .035)
        return original_json(path)
    for module in (container, work_controller, work_ledger, work_poll, work_view):
        module.read_json = metadata
    withheld = {}
    def poll(poller, key):
        time.sleep(.04 if int(time.monotonic()) % 90 >= 15 else .12)
        return original_read(poller, key)
    def ready(folder, world):
        time.sleep(.04)
        if folder.parent.name == token("interrupt-ready") and folder.name == "1":
            return None, None  # The writer cannot yet see this old generation's ready files.
        return original_ready(folder, world)
    def checkpoint_json(path):
        value = metadata(path)
        # Delay first visibility of real uploaded manifests while allowing other permits to progress.
        if path.parent.name == "uploaded" and value is not None:
            now = time.monotonic()
            if now < withheld.setdefault(path, now + .7):
                return None
            withheld.pop(path)
        return value
    work_poll.ReportPoller.read = poll
    work_poll.ReadyReads.inspect = staticmethod(ready)
    work_checkpoint_mail.read_json = checkpoint_json
    with singleton(state):
        journal = Journal(state)
        start = journal.start_group
        def delayed(head, **observations):
            slow = int(time.monotonic()) % 90 < 15
            time.sleep((2.4 if slow else .24) if cfg["seconds"] >= 3600 else (.8 if slow else .08))
            return start(head, **observations)
        journal.start_group = delayed
        server = Authority(journal, revision=cfg["revision"], **io_options(cfg))
        server.tick(startup=True)
        server.serve()


def fixture_driver(directory, chips):
    directory.mkdir()
    mapping = ["NPU ID Chip ID Chip Logic ID Chip Physical ID Chip Name"]
    metrics = []
    for i in range(chips):
        mapping.append(f"{i} 0 {i} {i} Ascend 910B1")
        metrics.extend([f"| {i} 910B1 | OK | 92.8 46 0 /0 |",
                        f"| 0 | 0000:c1:00.0 | 0 0 /0 1024 /65536 |"])
    metrics.append("| NPU Chip | Process id | Process name | Process memory(MB) |")
    # Shell builtins only. This executable never delegates to an installed driver.
    output = lambda rows: "printf '%s\\n' " + " ".join("'" + s + "'" for s in rows)
    shim = directory / "npu-smi"
    shim.write_text("#!/bin/sh\ncase \"$*\" in\n'info -m') " + output(mapping) + ";;\ninfo) "
                    + output(metrics) + ";;\n*) exit 2;;\nesac\n")
    shim.chmod(0o755)
    return shim


def worker(root, number, slot):
    from runqlib.cloud_devices import observe

    # This command runs as PID 1 in the fixture's private mount and PID namespaces.
    if os.getpid() != 1:
        raise RuntimeError("allocation needs a new PID namespace")
    subprocess.run(["mount", "-t", "tmpfs", "-o", "size=64m,mode=1777", "tmpfs", "/tmp"], check=True)
    os.environ["TMPDIR"] = "/tmp"
    cfg = read(root / "config.json")
    role = CASES[slot] if slot < len(CASES) else "bulk"
    chips = 2 if role != "bulk" else (1, 2, 4, 8)[slot % 4]
    if relays(cfg) and slot == 3:
        role, chips = "relay", 1
    local = root / "allocations" / str(number)
    local.mkdir(parents=True)
    shim = fixture_driver(local / "bin", chips)
    os.environ.update(PATH=str(shim.parent) + os.pathsep + os.path.dirname(sys.executable) + ":/usr/bin:/bin",
                      RUNQ_EXECUTOR="container", RUNQ_COORDINATED="1", RUNQ_SHARED_PUBLIC="1",
                      ASCEND_VISIBLE_DEVICES=",".join(map(str, range(chips))),
                      PYTHONPATH=str(root / "runtime"), RUNQ_HOME=str(local / "queue"))
    os.environ.pop("ASCEND_RT_VISIBLE_DEVICES", None)
    os.environ.pop("RUNQ_DISABLE_NPU", None)
    if Path(shutil.which("npu-smi")) != shim or len(observe()["cards"]) != chips:
        raise RuntimeError("CPU-only driver fixture is not installed")
    # All local dispatcher, sampler and rank descendants die with this PID namespace's init.
    deadline = time.monotonic() + 120
    while not (root/"state/authority/status.json").is_file():
        if time.monotonic() > deadline:
            raise TimeoutError("coordinator did not enroll")
        time.sleep(.2)
    cmd = [str(root / "runtime/runq"), "--json", "--root", str(local / "queue"),
           "batch", "join", str(root / "state"), "--labels", json.dumps(dict(role=role, allocation=str(number))),
           "--idle-seconds", str(cfg["seconds"] + 1800)]
    os.execv(cmd[0], cmd)


class Exercise:
    def __init__(self, root, cfg, *, existing=False):
        from runqlib.work_ledger import Journal
        self.root, self.cfg = root, cfg
        self.start = time.monotonic()
        self.rng = random.Random(cfg["seed"])
        self.slots = {}
        self.workers = {}
        self.number = self.serial = self.wave = 0
        self.writer = None
        self.paused_until = 0
        self.actions = set()
        self.victims = {}
        self.old_receipts = set()
        self.waits, self.max_wait = {}, {}
        self.epochs = set()
        self.max_permits = self.max_pending = self.peak_fleet = 0
        self.lease = 120 if cfg["seconds"] >= 3600 else 15
        self.last_seq = None
        self.last_pulse = self.start
        self.sessions = {}
        self.admission_since = {}
        self.payload_seen = set()
        self.start_wait = {}
        self.enrolled_at = {}
        self.last_usage = float("-inf")
        self.storage = {}
        self.visited = set()
        self.steps = 8
        self.relays = []
        self.state = root / "state"
        self.grant_seq = {}
        self.wait_bound = max(120, min(600, cfg["seconds"] * .2))
        if existing:
            self.j = Journal(self.state)
            return
        self.state.mkdir()
        self.state.chmod(0o777)
        initial = [self.task(kind + "-" + case, case if kind == "interrupt" else "bulk", 2)
                   for case in CASES for kind in ("interrupt", "reference")]
        initial += self.bulk(self.cfg["floor"] * 2)
        if self.cfg["revision"] >= 11:
            trial = self.task("capacity-regression", "bulk", 1)
            ids = ["fast", "recompute", "small"]
            trial.update(capacity=dict(key="capacity-regression", attempts=5, concurrent=1, instance_labels=["allocation"]), max_attempts=1,
                         variants=[dict(trial["variants"][0], id=k, restore_from=ids, memory_level=i,
                                        hbm_mib="whole") for i, k in enumerate(ids)])
            initial.append(trial)
        if relays(self.cfg):
            initial.append(self.donor())
        self.j = Journal(self.state, dict(schema="runq.workload.v1", id="mount-wall-clock", rolling=True,
                          lease_seconds=self.lease, admission_seconds=180, io_slots=4, tasks=initial))

    def event(self, kind, **values):
        with (self.root / "timeline.jsonl").open("a") as out:
            print(json.dumps(dict(elapsed_s=round(time.monotonic()-self.start, 2), event=kind, **values)), file=out)

    def task(self, name, role, chips):
        seconds = self.cfg["seconds"]
        delay = min(32., max(.35, seconds / 470)) * (self.rng.uniform(.65, 1.25) if name.startswith("bulk-") else .40)
        size = 128 * 1024 if name.startswith("bulk-") else 1024 * 1024
        return dict(id=name, allow_from_start=True, restart="checkpoint", checkpoint_keep=2,
                    priority=0 if name.startswith("bulk-") else 50, max_attempts=3,
                    variants=[dict(id=f"x{chips}", backend="npu", chips=chips, threads=1, ram_mib=32,
                                   hbm_mib=512, seconds=delay*self.steps+5, labels=dict(role=role),
                                   argv=[sys.executable, str(SCRIPT.with_name("r4_soak_rank.py")),
                                         *(["--group"] if io_options(self.cfg) else []),
                                         str(self.steps), str(delay), str(size)])])

    def donor(self):
        name = f"relay-{len(self.relays)}"
        self.relays.append(name)
        task = self.task(name, "relay", 1)
        task.update(priority=1, allow_yield=True)
        v = task["variants"][0]
        v.update(save_seconds=5, restore_seconds=5, seconds=600)
        v["argv"][-2] = "72"
        return task

    def relay(self, heads, remaining):
        name = self.relays[-1]
        h = heads.get(name, {})
        urgent = "urgent-" + name
        if h.get("state") == "running" and time.time()-h["started_at"] > 125 and urgent not in heads:
            self.revise([self.task(urgent, "relay", 1)])
        elif (h.get("state") == "accepted" and heads.get(urgent, {}).get("state") == "accepted"
              and remaining >= 1000):
            self.revise([self.donor()])

    def bulk(self, count):
        batch = []
        for _ in range(count):
            self.serial += 1
            width = self.rng.choice((1, 1, 1, 2, 2, 4))
            batch.append(self.task(f"bulk-{self.serial:06d}", "bulk", width))
        return batch

    def revise(self, rows):
        from runqlib.work_authority import operator_turn
        with operator_turn(self.state):
            self.j.refresh_plan()
            self.wave += 1
            self.j.revise(dict(id=f"wave-{self.wave}", base=self.j.revision, add=rows))
        self.event("publish", revision=self.wave, added=len(rows))

    def start_writer(self):
        log = (self.root / "coordinator.log").open("ab")
        with log:
            self.writer = subprocess.Popen([sys.executable, "-u", str(SCRIPT), "writer", str(self.root)],
                                           stdout=log, stderr=subprocess.STDOUT)
        self.last_pulse = time.monotonic()
        self.event("writer", pid=self.writer.pid)

    def allocate(self, slot):
        self.number += 1
        number = self.number
        log = self.root / "logs" / f"allocation-{number}.log"
        with log.open("ab") as out:
            proc = subprocess.Popen(["unshare", "-Urmpf", "--mount-proc", "--kill-child", sys.executable, "-u",
                                     str(SCRIPT), "worker", str(self.root), str(number), str(slot)],
                                    stdout=out, stderr=subprocess.STDOUT)
        self.slots[slot] = number
        self.workers[number] = proc
        self.enrolled_at[number] = time.monotonic()
        self.peak_fleet = max(self.peak_fleet, len(self.slots))
        self.event("allocate", slot=slot, allocation=number)

    def kill(self, slot, why):
        number = self.slots.pop(slot)
        proc = self.workers.pop(number)
        if proc.poll() is not None:
            raise RuntimeError(f"allocation {number} exited early rc={proc.returncode}")
        proc.kill()
        proc.wait(timeout=10)
        self.event("hard_preempt", slot=slot, allocation=number, why=why)

    def resize(self, n):
        for slot in sorted(set(self.slots) - set(range(n)), reverse=True):
            self.kill(slot, "fleet")
        for slot in sorted(set(range(n)) - set(self.slots)):
            self.allocate(slot)

    def named_faults(self, heads):
        from runqlib.shared_io import atomic_json
        for slot, case in enumerate(CASES):
            task = "interrupt-" + case
            h = heads.get(task, {})
            if h.get("state") not in {"claimed", "running", "accepted"}:
                continue
            area = self.j.attempt(h)
            if case not in self.victims and h["generation"] == 1:
                if case == "ready":
                    found = all((area / "ready" / str(i)).is_file() for i in range(2))
                else:
                    found = (area / "checkpoints/2/complete.json").is_file() and (
                        area / ("partial-upload.json" if case == "upload" else "computing-0.json")).is_file()
                if found:
                    self.kill(slot, case)
                    self.victims[case] = dict(owner=h["owner"], previous=1, state=h["state"])
                    self.event("targeted_preemption", case=case, **self.victims[case])
                    self.allocate(slot)
            if h["generation"] > 1 and case in self.victims and case not in self.old_receipts:
                old = area.parent / "1"
                atomic_json(old / "node-0.json", dict(state="completed", rank_observations=[]))
                # A delayed request from the fenced generation has no uploaded bytes.
                atomic_json(self.state / "authority/io/pending" / ("late-" + case + ".json"),
                            dict(task=task, owner=self.victims[case]["owner"], generation=1, rank=0, step=999,
                                 pin=False, vote=False))
                self.old_receipts.add(case)
                self.event("late_receipt", case=case, current=h["generation"])

    def examine(self, heads, pulse, draining):
        now = time.monotonic()
        counts = Counter(s["state"] for s in heads.values())
        if counts["blocked"]:
            raise AssertionError([(k, v.get("reason")) for k, v in heads.items() if v["state"] == "blocked"][:8])
        for number, proc in self.workers.items():
            if proc.poll() is not None:
                raise RuntimeError(f"allocation {number} exited (rc {proc.returncode})")
        permits = sum(1 for _ in (self.state / "authority/io/permits").glob("*.json"))
        self.max_permits = max(permits, self.max_permits)
        self.max_pending = max(pulse.get("io_pending", 0), self.max_pending)
        if io_options(self.cfg):
            # Only the three deliberately fenced requests use the mailbox in a fresh 007 batch.
            if permits or pulse.get("io_active"):
                raise AssertionError("single-instance group used a global upload permit")
            if pulse and (pulse["io_slots"], pulse["io_workers"]) != (32, 16):
                raise AssertionError("coordinator differs from R4 007")
        elif permits > 4:
            raise AssertionError("checkpoint I/O cap exceeded")
        if self.writer.poll() is not None:
            raise RuntimeError(f"coordinator exited rc={self.writer.returncode}")
        if pulse:
            epoch = (pulse["epoch"], pulse["seq"])
            if epoch != self.last_seq:
                self.last_pulse, self.last_seq = now, epoch
                self.epochs.add(epoch[0])
        if not self.paused_until and now-self.last_pulse > max(90, self.lease*1.5):
            raise RuntimeError("writer stopped advancing")
        pending = [self.j.config["tasks"][k]["variants"][0] for k, s in heads.items()
                   if s["state"] == "pending"]
        occupied = {}
        for h in heads.values():
            if h["state"] in {"claimed", "running", "handover"}:
                for part in h["parts"]:
                    occupied.setdefault(part["node"], set()).update(x[1] for x in part["slots"])
        readers = {}
        for path in (self.state / "authority/workers").glob("*.json"):
            rec = read(path)
            if rec and not rec.get("stopped"):
                readers[path.stem] = rec
        waiting = set()
        for key, rec in readers.items():
            number = int(rec.get("labels", {}).get("allocation", -1))
            if number not in self.workers:
                continue
            self.visited.add(number)
            self.sessions[number] = key
            role = rec["labels"]["role"]
            if role != "bulk":
                continue
            eligible = [v for v in pending if v["labels"]["role"] == role]
            free = {c["physical"] for c in rec["chips"] if c["observed"] and not c["peers"]} - occupied.get(key, set())
            if any(v["chips"] <= len(free) for v in eligible):
                waiting.add(key)
                self.waits.setdefault(key, now)
                # A fresh dispatch ends this idle interval even when another lane still fits.
                seen_grant = rec.get("grant_seen")
                if self.grant_seq.get(key) != seen_grant:
                    self.grant_seq[key] = seen_grant
                    self.waits[key] = now
                age = now - self.waits[key]
                self.max_wait[key] = max(age, self.max_wait.get(key, 0))
                if age > self.wait_bound:
                    raise RuntimeError(f"continuous fit on idle chips without dispatch {key} {age:.1f}s")
        self.waits = {k:v for k,v in self.waits.items() if k in waiting}
        for number in self.workers.keys() - self.visited:
            if now - self.enrolled_at[number] > self.wait_bound:
                raise RuntimeError(f"live allocation never reported {number}")
        # A claimed group does not end the wait for real work. Check all-rank readiness to payload.
        for h in heads.values():
            if h["state"] not in {"claimed", "running"} or h["owner"] not in readers:
                continue
            if int(readers[h["owner"]].get("labels", {}).get("allocation", -1)) not in self.workers:
                continue
            ident = (h["task"], h["generation"])
            if ident in self.payload_seen:
                continue
            began = self.admission_since.setdefault(ident, now)
            if (self.j.attempt(h) / "payload-0.json").exists():
                self.payload_seen.add(ident)
                self.admission_since.pop(ident)
                self.start_wait[h["owner"]] = max(self.start_wait.get(h["owner"], 0), now-began)
            elif now-began > self.wait_bound:
                raise RuntimeError(f"live claim without payload {h['task']} g{h['generation']} {now-began:.0f}s")
        if now-self.last_usage >= (180 if self.cfg["seconds"] >= 3600 else 20):
            for label, option in (("allocated_kib", "-k"), ("inodes", "--inodes")):
                du = subprocess.run(["du", option, "-s", str(self.state)], text=True, capture_output=True,
                                    env=dict(os.environ, LC_ALL="C"), timeout=60)
                if du.returncode and (not du.stdout or any("No such file" not in msg for msg in du.stderr.splitlines())):
                    raise RuntimeError(f"observer volume sample failed {du.stderr[-400:]}")
                self.storage[label] = int(du.stdout.split()[0])
            if self.storage["allocated_kib"] > 12*1024**2:
                raise RuntimeError("fixture volume exceeded its 12 GiB output budget")
            self.last_usage = now
        item = dict(elapsed_s=round(now-self.start, 1), allocation_count=len(self.workers), total=len(heads),
                    counts=counts, permits=permits, targeted_preemptions=sorted(self.victims), epochs=len(self.epochs),
                    dispatch_wait_max_s=round(max(self.max_wait.values(), default=0),1), draining=draining,
                    storage=self.storage, claim_to_payload_max_s=round(max(self.start_wait.values(), default=0),1),
                    coord={k:pulse.get(k) for k in ("seq", "poll_s", "ready_waiting", "starts_committed", "io_pending",
                                                    "io_slots", "io_workers", "io_active", "writer_phases_s")})
        if self.writer.pid:
            try:
                status = Path(f"/proc/{self.writer.pid}/status").read_text().splitlines()
                item["writer_rss_kib"] = int(next(s.split()[1] for s in status if s.startswith("VmRSS:")))
                item["writer_fds"] = len(list(Path(f"/proc/{self.writer.pid}/fd").iterdir()))
            except FileNotFoundError:
                pass
        write(self.root / "observer.json", item)
        return counts, item

    def run(self):
        cfg, duration = self.cfg, self.cfg["seconds"]
        drain = DrainWatch(duration)
        long = duration >= 3600
        self.start_writer()
        self.resize(cfg["floor"])
        cadence = 5 if long else 1
        next_sample = next_wave = 0
        while True:
            now = time.monotonic()
            t = now - self.start
            if self.paused_until and now >= self.paused_until:
                self.writer.send_signal(signal.SIGCONT)
                self.paused_until = 0
                self.last_pulse = now
                self.event("continue_writer")
            changes = [(.12, "growth", cfg["peak"]), (.35, "collapse", cfg["floor"]),
                       (.56, "regrowth", cfg["peak"])]
            if cfg["burst"] > cfg["peak"]:
                changes += [(.72, "burst", cfg["burst"]), (.80, "after_burst", cfg["peak"])]
            for fraction, label, size in changes:
                if t >= duration*fraction and label not in self.actions:
                    self.resize(size)
                    self.actions.add(label)
                    self.event(label, size=size)
            if t >= duration*.45 and "pause" not in self.actions:
                self.writer.send_signal(signal.SIGSTOP)
                self.actions.add("pause")
                self.paused_until = now+self.lease+3
                self.event("pause_writer", seconds=self.lease+3)
            if t >= duration*.65 and not self.paused_until and "restart" not in self.actions:
                self.writer.kill()
                self.writer.wait()
                self.actions.add("restart")
                self.start_writer()
            heads = self.j.refresh().copy()
            heads.update({k: self.j.get(k) for k in self.j.config["tasks"] if k not in heads})
            self.named_faults(heads)
            if self.relays and not self.paused_until:
                self.relay(heads, duration - t)
            pulse = read(self.state / "authority/status.json", {})
            draining = t >= duration - min(duration*.12, 360)
            counts, item = self.examine(heads, pulse, draining)
            if now >= next_sample:
                self.event("sample", **{k:v for k,v in item.items() if k != "elapsed_s"})
                next_sample = now + (30 if long else 5)
            if not draining and now >= next_wave and not self.paused_until:
                if counts["pending"] < max(4, len(self.slots)):
                    self.revise(self.bulk(max(8, len(self.slots)*2)))
                next_wave = now+max(8, min(80, duration/60))
            if t >= duration:
                if counts["accepted"] == len(heads) and not any(io_mailboxes(self.state).values()):
                    break
                drain.check(now, counts)
            time.sleep(cadence)
        self.release()
        return self.verify(heads)

    def release(self):
        from runqlib.work_authority import operator_turn
        with operator_turn(self.state):
            self.j.refresh_plan()
            self.j.revise(dict(id="seal-after-verification", base=self.j.revision, seal=True))
        self.event("seal", allocations=len(self.workers))
        end = time.monotonic() + self.wait_bound
        while time.monotonic() < end:
            confirmed = 0
            for number, proc in self.workers.items():
                rc = proc.poll()
                if rc not in (None, 0):
                    raise RuntimeError(f"allocation {number} exited during release {rc}")
                row = read(self.state/"authority/grants"/(self.sessions[number]+".json"), {})
                if rc == 0 and row.get("disposition") == "confirmed":
                    confirmed += 1
            if confirmed == len(self.workers):
                self.event("all_released", confirmed=confirmed)
                return
            time.sleep(2)
        raise TimeoutError(f"release handshake {confirmed}/{len(self.workers)}")

    def verify(self, heads):
        if set(self.victims) != set(CASES) or self.old_receipts != set(CASES) or len(self.epochs) < 2:
            raise AssertionError("missing fault or restart coverage")
        if self.peak_fleet != self.cfg["burst"] or self.wave < 1:
            raise AssertionError("missing capacity or rolling revision coverage")
        if not set(self.workers) <= self.visited:
            raise AssertionError("surviving allocation was never observed")
        summary, shard_bytes = self.verify_outputs(heads)
        fallback = heads.get("capacity-regression", {})
        if self.cfg["revision"] >= 11 and (fallback.get("variant") != "small" or fallback["failures"]
                or len(fallback.get("capacity_failures", [])) != 2):
            raise AssertionError("independent capacity retries missing")
        transfers = []
        for name in self.relays:
            donor = heads[name]
            receiver = heads["urgent-" + name]
            if (donor.get("yield_count") != 1 or donor["generation"] != 2 or receiver["generation"] != 1
                    or not receiver.get("promoted_at") or receiver.get("victims") != {name: 1}):
                raise AssertionError(f"unmatched handover {name}")
            area = self.j.attempt(donor)
            ack = read(area.parent / "1/yield-ack.json")
            step = read(self.state / ack["manifest"])["step"]
            if not step or read(area / "result-0.json")["resumed"] != step:
                raise AssertionError(f"wrong return step {name}")
            transfers.append(dict(task=name, resume_step=step,
                           request_start_s=round(receiver["started_at"]-receiver["claimed_at"], 2)))
        sizes = [p.stat().st_size for p in self.state.glob("attempts/*/*/checkpoints/*/tmp*") if p.is_file()]
        delays = sorted(self.max_wait.values())
        return dict(status="passed", elapsed_s=round(time.monotonic()-self.start,2), accepted_once=len(heads),
                    recovered=summary, capacity=fallback.get("capacity_failures"), handovers=transfers, epochs=sorted(self.epochs), allocations=self.number, peak=self.peak_fleet,
                    observed_allocations=len(self.visited), released=len(self.workers),
                    claim_to_payload_session_max_s=round(max(self.start_wait.values(), default=0), 2), revisions=self.wave, max_permits=self.max_permits,
                    max_pending=self.max_pending, final_io_mailboxes_empty=True, final_shard_bytes_verified=shard_bytes,
                    interrupted_temp_files=len(sizes), interrupted_temp_bytes=sum(sizes),
                    session_max_wait_p95_max_s=[round(delays[math.ceil(.95*len(delays))-1],1),round(delays[-1],1)] if delays else [],
                    seed=self.cfg["seed"])

    def verify_outputs(self, heads, *, inherited_endpoints=None):
        if set(heads) != self.j.config["tasks"].keys():
            raise AssertionError("final task set differs from the frozen plan")
        summary = {}
        shard_bytes = 0
        for key, head in heads.items():
            states = [read(self.j.file(key, i)) for i in range(1, head["revision"]+1)]
            if any(not s or s["revision"] != i for i, s in enumerate(states, 1)):
                raise AssertionError(f"gap in transition history {key}")
            if head["state"] != "accepted" or sum(s["state"] == "accepted" for s in states) != 1:
                raise AssertionError(f"acceptance count {key}")
            width = len(head["parts"][0]["slots"])
            size = int(self.j.config["tasks"][key]["variants"][0]["argv"][-1])
            area = self.j.attempt(head)
            group, cp_gen = (inherited_endpoints or {}).get(key, (area / "checkpoints" / str(self.steps), head["generation"]))
            cp = read(group / "complete.json")
            if (not cp or cp["world"] != width or len(cp["ranks"]) != width or cp["generation"] != cp_gen
                    or cp["step"] != self.steps or cp["variant"] != head["variant"]):
                raise AssertionError(f"missing final all-rank checkpoint {key}")
            restored = []
            for rank in range(width):
                result = read(area / f"result-{rank}.json")
                if io_options(self.cfg):
                    start = result["resumed"]
                    expected_steps = [s for s in (2, 4, self.steps) if s > start] or [self.steps]
                    saves = result["group_saves"]
                    if ([x["step"] for x in saves] != expected_steps
                            or any(not 0 < x["write"] <= x["seconds"] for x in saves)):
                        raise AssertionError(f"missing autonomous save {key} rank {rank}")
                rec = cp["ranks"][rank]
                data = (group / rec["sha256"]).read_bytes()
                value = bytes.fromhex(expected(key, rank, self.steps))
                reference = self.steps.to_bytes(4, "big") + (value * ((size - 4 + 31) // 32))[:size - 4]
                if (data != reference or rec["rank"] != rank or rec["bytes"] != size or rec["generation"] != cp_gen
                        or result["generation"] != head["generation"] or rec["step"] != self.steps
                        or result["value"] != value.hex() or hashlib.sha256(data).hexdigest() != rec["sha256"]
                        or result["step"] != self.steps):
                    raise AssertionError(f"payload differs {key} rank {rank}")
                shard_bytes += len(data)
                restored.append(result["resumed"])
            if key.startswith("interrupt-"):
                case = key.split("-", 1)[1]
                old = area.parent / "1"
                if (head["owner"] == self.victims[case]["owner"] or head["generation"] <= 1
                        or restored != [0 if case == "ready" else 2]*width or (old/"checkpoints/999/complete.json").exists()
                        or case == "upload" and (old/"checkpoints/4/complete.json").exists()):
                    raise AssertionError(f"incorrect recovery {key} {restored}")
                ref = self.j.attempt(heads["reference-"+case])
                for r in range(width):
                    if read(area/f"result-{r}.json")["value"] != read(ref/f"result-{r}.json")["value"]:
                        raise AssertionError(f"result differs from uninterrupted reference {key}")
                summary[case] = dict(task=key, old_owner=self.victims[case]["owner"], new_owner=head["owner"],
                                     generation=head["generation"], restored_steps=restored)
        return summary, shard_bytes

    def close(self):
        for proc in [*self.workers.values(), self.writer]:
            if proc is not None and proc.poll() is None:
                proc.kill()
                proc.wait(timeout=20)


def main():
    if len(sys.argv)>1 and sys.argv[1] in {"writer", "worker"}:
        root = Path(sys.argv[2])
        sys.path.insert(0,str(root/"runtime"))
        if sys.argv[1] == "writer":
            coordinator(root)
        else:
            worker(root, *map(int, sys.argv[3:]))
        return
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--program", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seconds", type=int, required=True)
    p.add_argument("--floor", type=int, default=8)
    p.add_argument("--peak", type=int, default=32)
    p.add_argument("--burst", type=int)
    p.add_argument("--seed", type=int, required=True)
    a = p.parse_args()
    root = a.out.resolve()
    root.mkdir(exist_ok=False, parents=True)
    cfg = dict(unpack(a.program, root), seconds=a.seconds, floor=a.floor, peak=a.peak, burst=a.burst or a.peak, seed=a.seed)
    if not 4 <= cfg["floor"] <= cfg["peak"] <= cfg["burst"] or a.seconds < 60:
        raise ValueError("invalid test duration or number of allocations")
    write(root/"config.json", cfg)
    (root/"logs").mkdir()
    os.environ.update(RUNQ_AUTHORITY_HOME=str(root/"private-host"), RUNQ_SHARED_PUBLIC="1", PYTHONDONTWRITEBYTECODE="1")
    sys.path.insert(0,str(root/"runtime"))
    ex = None
    try:
        ex = Exercise(root,cfg)
        result = ex.run()
        write(root/"result.json",result)
        print(json.dumps(result), flush=True)
    except BaseException as e:
        write(root/"result.json",dict(status="failed", error=repr(e), trace=traceback.format_exc(), at=time.time()))
        raise
    finally:
        if ex:
            ex.close()


if __name__ == "__main__":
    main()
