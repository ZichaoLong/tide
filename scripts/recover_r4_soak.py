#!/usr/bin/env python3
"""Cold-start the shipped writer and new allocations on a copy of a stopped soak fixture."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

from check_r4_soak import CASES, DrainWatch, Exercise, io_mailboxes, read, unpack, write


def timeline(root):
    return [json.loads(line) for line in (root / "timeline.jsonl").read_text().splitlines()]


def stopped_counts(old):
    initial = Counter(h["state"] for h in old.values())
    if set(initial) != {"accepted", "running"}:
        raise ValueError(f"expected a stopped fixture draining its last running tasks: {initial}")
    return initial


def recover(ex, source):
    from runqlib.work_ledger import Journal

    ex.number = max(e["allocation"] for e in timeline(source) if e["event"] == "allocate")
    old = ex.j.refresh().copy()
    stopped_counts(old)
    if old.keys() != ex.j.config["tasks"].keys():
        raise ValueError("missing heads in original workload")
    old_epoch = read(ex.state / "authority/status.json")["epoch"]
    ex.start_writer()
    ex.resize(ex.cfg["peak"])
    drain = DrainWatch(ex.cfg["seconds"])
    while True:
        heads = ex.j.refresh().copy()
        pulse = read(ex.state / "authority/status.json", {})
        counts, _ = ex.examine(heads, pulse, True)
        if (counts["accepted"] == len(old) and not any(io_mailboxes(ex.state).values())
                and pulse["epoch"] != old_epoch and ex.visited == ex.workers.keys()):
            break
        drain.check(time.monotonic(), counts)
        time.sleep(5)

    ex.release()
    if Journal(source / "state").refresh() != old:
        raise AssertionError("the source journal changed during recovery")
    return audit(ex, source)


def released_sessions(ex, original_events):
    old_ids = {e["allocation"] for e in original_events if e["event"] == "allocate"}
    events = timeline(ex.root)
    new_ids = {e["allocation"] for e in events if e["event"] == "allocate"}
    released = [e for e in events if e["event"] == "all_released"]
    if (new_ids & old_ids or len(new_ids) != ex.cfg["peak"] or len(released) != 1
            or released[0]["confirmed"] != len(new_ids)):
        raise AssertionError("missing observed exits and confirmed releases for the new allocations")
    sessions = {}
    for path in (ex.state / "node-history").glob("*.json"):
        row = read(path)
        number = int(row.get("labels", {}).get("allocation", -1))
        if number in new_ids:
            grant = read(ex.state / "authority/grants" / path.name)
            if (number in sessions or row.get("stopped_reason") != "confirmed" or not grant.get("release")
                    or grant.get("session") != path.stem or grant.get("disposition") != "confirmed"):
                raise AssertionError(f"incorrect release for allocation {number}")
            sessions[number] = path.stem
    if sessions.keys() != new_ids:
        raise AssertionError("release confirmations missing from the journal")
    return sessions, released[0]["elapsed_s"]


def audit(ex, source):
    from runqlib.work_ledger import Journal

    previous = Journal(source / "state")
    old, heads = previous.refresh(), ex.j.refresh()
    initial = stopped_counts(old)
    if old.keys() != heads.keys() or previous.identity != ex.j.identity or read(source / "config.json") != ex.cfg:
        raise AssertionError("the recovered batch differs from the original")
    original_events = timeline(source)
    ex.victims = {e["case"]: e for e in original_events if e["event"] == "targeted_preemption"}
    if set(ex.victims) != set(CASES):
        raise AssertionError("the original named preemptions are missing")
    sessions, elapsed = released_sessions(ex, original_events)
    tail, inherited = {}, {}
    completed_receipts = []
    for key, h in old.items():
        final = heads[key]
        if h["state"] == "accepted":
            if final != h:
                raise AssertionError(f"previous acceptance changed: {key}")
            continue
        changes = [read(ex.j.file(key, rev)) for rev in range(h["revision"] + 1, final["revision"] + 1)]
        if final["generation"] == h["generation"]:
            # A stopped writer may have received completion but died before publishing acceptance.
            area = previous.attempt(h)
            if (len(changes) != 1 or changes[0]["state"] != "accepted" or final["owner"] != h["owner"]
                    or final["parts"] != h["parts"] or final["variant"] != h["variant"]
                    or not (area / "checkpoints" / str(ex.steps) / "complete.json").is_file()
                    or any(read(area / f"node-{i}.json", {}).get("state") != "completed"
                           for i in range(len(h["parts"])))):
                raise AssertionError(f"acceptance without original completion evidence: {key}")
            world = sum(len(part["slots"]) for part in h["parts"])
            for rank in range(world):
                result = read(area / f"result-{rank}.json")
                if not result or result != read(ex.j.attempt(final) / f"result-{rank}.json"):
                    raise AssertionError(f"missing result before writer shutdown: {key} rank {rank}")
            completed_receipts.append(key)
            continue
        losses = [s for s in changes if s["state"] == "pending" and s.get("reason") == "lost_participant"
                  and s["generation"] == h["generation"]]
        if (len(losses) != 1 or final["generation"] != h["generation"] + 1
                or final["owner"] not in sessions.values() or final["owner"] == h["owner"]):
            raise AssertionError(f"missing fenced handoff: {key}")
        selected = losses[0].get("checkpoint") or {}
        step = selected.get("step", 0)
        old_points = previous.attempt(h).glob("checkpoints/*/complete.json")
        previous_step = max((int(p.parent.name) for p in old_points), default=0)
        if step < previous_step or step > ex.steps or (final.get("checkpoint") or {}) != selected:
            raise AssertionError(f"older checkpoint selected: {key} {step}")
        area = ex.j.attempt(final)
        world = len(final["parts"][0]["slots"])
        for rank in range(world):
            if (read(area / f"payload-{rank}.json")["start"] != step
                    or read(area / f"result-{rank}.json")["resumed"] != step):
                raise AssertionError(f"incorrect resume: {key} rank {rank}")
        tail[key] = dict(last_complete_at_stop=previous_step, old_owner=h["owner"], old_generation=h["generation"],
                         generation=final["generation"], new_owner=final["owner"], ranks=world, resumed_step=step)
        if step == ex.steps and not (area / "checkpoints" / str(step) / "complete.json").exists():
            # The frozen step-driven fixture writes only results when all work was already committed.
            # Follow precisely the previous generation's endpoint adopted by the writer and every rank.
            group = ex.j.attempt(h) / "checkpoints" / str(step)
            if ex.state / selected["manifest"] != group / "complete.json" or selected["world"] != world:
                raise AssertionError(f"endpoint checkpoint is outside the fenced generation: {key}")
            inherited[key] = (group, h["generation"])

    cases, verified_bytes = ex.verify_outputs(heads, inherited_endpoints=inherited)
    remaining = io_mailboxes(ex.state)
    if any(remaining.values()) or any((ex.state / "authority/workers").glob("*.json")):
        raise AssertionError("mailbox entries remain after confirmed release")
    before = read(source / "state/authority/status.json")
    pulse = read(ex.state / "authority/status.json")
    if pulse["epoch"] == before["epoch"]:
        raise AssertionError("missing new coordinator epoch")
    return dict(status="passed", mode="cold_recovery_on_copy", elapsed_to_release_s=elapsed,
                original_counts=initial, accepted_once=len(heads), old_accepted_unchanged=initial["accepted"],
                accepted_from_existing_completion=sorted(completed_receipts), cold_tail=tail,
                inherited_final_checkpoints=sorted(inherited), named_fault_recoveries=cases,
                verified_final_shard_bytes=verified_bytes, io_before=io_mailboxes(previous.path), io_after=remaining,
                fresh_allocations=len(sessions), releases_confirmed=len(sessions), worker_mailboxes_after=0,
                old_epoch=before["epoch"], new_epoch=pulse["epoch"], program_sha256=ex.cfg["program_sha256"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", required=True, type=Path, help="stopped original fixture, retained read-only")
    p.add_argument("--program", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--audit", action="store_true", help="read-only verification of the released recovery copy")
    a = p.parse_args()
    root, source = a.out.resolve(), a.source.resolve()
    if source == root or source in root.parents or read(source / "result.json", {}).get("status") != "failed":
        p.error("use a new, separate directory and a terminated failed fixture")
    if a.audit:
        cfg = read(root / "config.json")
        if hashlib.sha256(a.program.read_bytes()).hexdigest() != cfg["program_sha256"]:
            p.error("program identity differs from the recovery copy")
        sys.path.insert(0, str(root / "runtime"))
        print(json.dumps(audit(Exercise(root, cfg, existing=True), source), indent=2))
        return
    root.mkdir(exist_ok=False, parents=True)
    ex = None
    try:
        cfg = read(source / "config.json")
        for key, value in unpack(a.program, root).items():
            if cfg[key] != value:
                raise ValueError(f"program identity differs from original: {key}")
        write(root / "config.json", cfg)
        (root / "logs").mkdir()
        # Preserve internal shard hardlinks and host identity. The two trees have distinct inodes.
        subprocess.run(["cp", "-a", "--reflink=auto", source / "state", source / "private-host", root], check=True)
        os.environ.update(RUNQ_AUTHORITY_HOME=str(root / "private-host"), RUNQ_SHARED_PUBLIC="1",
                          PYTHONDONTWRITEBYTECODE="1")
        sys.path.insert(0, str(root / "runtime"))
        ex = Exercise(root, cfg, existing=True)
        result = recover(ex, source)
        write(root / "result.json", result)
        print(f"PASS accepted={result['accepted_once']} fresh_releases={result['releases_confirmed']}", flush=True)
    except BaseException as e:
        write(root / "result.json", dict(status="failed", error=repr(e), trace=traceback.format_exc(), at=time.time()))
        raise
    finally:
        if ex:
            ex.close()


if __name__ == "__main__":
    main()
