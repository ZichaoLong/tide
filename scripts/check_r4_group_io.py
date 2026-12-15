#!/usr/bin/env python3
"""Replay ordinary saves with no coordinator, then mix them with a frozen legacy backlog."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
from unittest.mock import patch


def load(program):
    sys.path.insert(0, str(program.resolve()) + "/payload/runq")


def data(task, rank, step):
    digest = hashlib.sha256(f"{task}/{rank}/{step}".encode()).digest()
    return digest * (4096 if rank == 0 else 128)


def old_ranks(program, root):
    load(program)
    from runqlib.work_ledger import Journal
    from runqlib.work_checkpoint_mail import save

    def send(i):
        task, rank = f"old-{i//2}", i % 2
        j = Journal.for_rank(root, task)
        return save(j, j.get(task), rank, 2, 1, writer=lambda f: f.write(data(task, rank, 1)),
                    pin=False, yield_back=False)
    with ThreadPoolExecutor(98) as pool:
        assert sum(r["complete"] for r in pool.map(send, range(98))) == 49


def trial(root, count, previous):
    from runqlib import work_checkpoint_mail as mail
    from runqlib.work_ledger import Journal, latest_checkpoint, recovery_checkpoint

    widths = {f"new-{i}": (1, 2, 4, 8)[i % 4] for i in range(count)}
    old = {f"old-{i}": 2 for i in range(49)} if previous else {}
    tasks = [
        dict(id=k, checkpoint_keep=2, restart="checkpoint", variants=[
            dict(id="v", backend="npu", chips=w, threads=1, ram_mib=1, hbm_mib=1, argv=["true"])])
        for k, w in {**widths, **old}.items()
    ]
    j = Journal(root, dict(schema="runq.workload.v1", rolling=True, admission_seconds=90,
                           id="checkpoint-pressure", io_slots=4, tasks=tasks))
    for k, w in {**widths, **old}.items():
        decision = dict(variant="v", parts=[dict(node=k, slots=[[i, 0] for i in range(w)])])
        assert j.start_group(j.claim(j.get(k), k, decision))
    box = root / "authority/io"

    def names(kind):
        return {p.name for p in (box / kind).glob("*.json")}

    pending = None
    peak = 0
    drain = None
    try:
        if previous:
            pending = subprocess.Popen([sys.executable, "-IB", __file__, "--legacy-client", previous, root])
            until = time.monotonic() + 30
            while len(names("pending")) < 98:
                if time.monotonic() > until or pending.poll() is not None:
                    raise RuntimeError("legacy uploaders failed to reach the barrier")
                time.sleep(.05)
        initial = names("pending")
        count_ranks = sum(widths.values())
        start = threading.Barrier(count_ranks, timeout=60)

        def rank_job(k, rank):
            jr = Journal.for_rank(root, k)
            claim = jr.get(k)
            start.wait()
            durations = []
            for step in (1, 2, 3):
                begin = time.monotonic()
                def upload(out):
                    if rank == 0 and k == "new-0" and step == 2:
                        time.sleep(.2)
                    out.write(data(k, rank, step))
                result = mail.save(jr, claim, rank, widths[k], step, writer=upload,
                                   mode="group", pin=False, yield_back=False)
                assert result["complete"] and result["step"] == step
                durations.append(time.monotonic() - begin)
            return durations

        with ThreadPoolExecutor(count_ranks) as workers:
            futures = [workers.submit(rank_job, k, rank) for k, w in widths.items() for rank in range(w)]
            durations = sorted(d for f in futures for d in f.result(timeout=100))
        assert not names("permits") and names("pending") == initial
        assert not names("uploaded") and not names("answers") and not names("handover")
        for key in widths:
            area = j.attempt(j.get(key))
            assert {p.name for p in (area / "checkpoints").iterdir()} == {"2", "3"}
            for step in (2, 3):
                assert latest_checkpoint(area, step=step)["world"] == widths[key]
        if pending:
            # Inject delay only in the coordinator's reads of requests and upload notifications.
            read = mail.read_json
            def delayed(path):
                time.sleep(.095 if path.parent.name == "uploaded" else .035)
                return read(path)
            begin = time.monotonic()
            with patch.object(mail, "read_json", delayed), ThreadPoolExecutor(16) as pool:
                while pending.poll() is None or names("permits") or names("pending"):
                    mail.service(j, pool=pool, parallel=16, slots=32, quantum=1)
                    peak = max(peak, len(names("permits")))
                    assert peak <= 32
                    if time.monotonic() - begin > 90:
                        raise TimeoutError("legacy requests did not drain")
                    time.sleep(.05)
            drain = round(time.monotonic() - begin, 3)
            assert pending.wait(timeout=5) == 0 and not names("answers") and not names("uploaded")
            for key in old:
                assert latest_checkpoint(j.attempt(j.get(key)))["world"] == 2

        # Give a different owner the protected recovery point and inject a late old writer.
        claim = j.get("new-0")
        cp = recovery_checkpoint(j, claim, yielded=False)
        assert cp["step"] == 3
        decision = dict(variant="v", parts=[dict(node="replacement", slots=[[0, 0]])])
        new = j.claim(j.transition(claim, "pending", checkpoint=cp), "replacement", decision)
        assert j.start_group(new)
        try:
            mail.save(j, claim, 0, 1, 4, writer=lambda f: f.write(b"late"), mode="group", pin=False, yield_back=False)
        except ValueError as exc:
            assert "generation" in str(exc)
        else:
            raise AssertionError("late writer accepted")
        assert latest_checkpoint(j.attempt(claim))["step"] == 3
        assert new["checkpoint"] == cp
        return dict(instances=count, ranks=count_ranks, writes=len(durations), complete_groups=3*count,
                    off_coordinator=True, rank_save_p95_s=round(durations[math.ceil(.95*len(durations))-1], 3),
                    rank_save_max_s=round(durations[-1], 3), legacy=len(initial), legacy_peak=peak,
                    legacy_drain_s=drain, recovery_step=cp["step"], late_rejected=True)
    finally:
        if pending and pending.poll() is None:
            pending.kill()
            pending.wait()


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--legacy-client":
        old_ranks(Path(sys.argv[2]), Path(sys.argv[3]))
        sys.exit()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("program", type=Path)
    parser.add_argument("previous", type=Path)
    args = parser.parse_args()
    load(args.program)
    for count in (32, 64, 200):
        with tempfile.TemporaryDirectory() as work:
            print(json.dumps(trial(Path(work) / "state", count, args.previous if count == 200 else None)), flush=True)
