#!/usr/bin/env python3
"""Replay 32 ready sessions with and without a single unreadable node receipt on a frozen program."""
import argparse
from concurrent.futures import ThreadPoolExecutor, wait
import json
import os
from pathlib import Path
import sys
import tempfile
import time
import zipfile

def replay(root, revision, introduce_error):
    from runqlib.shared_io import atomic_json
    from runqlib.work_authority import Authority, singleton
    from runqlib.work_ledger import Journal
    from runqlib.work_poll import ReadyReads

    os.environ["RUNQ_AUTHORITY_HOME"] = str(root / "identity")
    tasks = [dict(id=f"task-{i:02}", variants=[dict(id="cpu", backend="cpu", threads=1, ram_mib=1, argv=["true"])])
             for i in range(32)]
    journal = Journal(root / "state", dict(schema="runq.workload.v1", id="receipt-test", rolling=True,
                                            lease_seconds=120, tasks=tasks))

    def started():
        return {k for k in journal.config["tasks"] if journal.get(k)["state"] == "running"}

    with singleton(journal.path), ThreadPoolExecutor(max_workers=8) as pool:
        coord = Authority(journal)
        coord.start_pool = pool
        reads = coord.ready_reads = ReadyReads()
        try:
            for i, t in enumerate(tasks):
                key = f"node-{i:02}"
                coord.raw[key] = (dict(id=key, seq=2), False)
                coord.first[key] = 1
                coord.fresh[key] = time.monotonic()
                h = journal.claim(journal.get(t["id"]), key, dict(variant="cpu", start_fence=True,
                                  parts=[dict(node=key, slots=[], labels={})]))
                atomic_json(journal.attempt(h) / "ready/0", dict(rank=0))
                if i == 0:
                    receipt = journal.attempt(h) / "node-0.json"
                    atomic_json(receipt, dict(state="queued"))
            if introduce_error:
                receipt.chmod(0)
                if os.access(receipt, os.R_OK):
                    raise RuntimeError("replay needs a user subject to the 000 file mode")
            reads.update(journal, journal.refresh())
            wait(list(reads.pending.values()))
            exception = None
            try:
                until = time.monotonic() + 12
                while time.monotonic() < until:
                    coord.start_ready(journal.refresh())
                    if len(started()) == 32 - int(introduce_error):
                        break
                    time.sleep(.025)
            except PermissionError as exc:
                if Path(exc.filename) != receipt:
                    raise
                exception = type(exc).__name__
            before = len(started())
            bad_started = tasks[0]["id"] in started()
            if introduce_error:
                receipt.chmod(0o644)
                until = time.monotonic() + 16
                while len(started()) < 32 and time.monotonic() < until:
                    coord.start_ready(journal.refresh())
                    time.sleep(.025)
            final = len(started())
            assert final == 32 and (not introduce_error or not bad_started)
            if revision >= 6:
                assert exception is None and before == 32 - int(introduce_error)
            elif introduce_error:
                assert exception == "PermissionError"
            return dict(start_error=exception, started_before_permission_repair=before, started_after=final)
        finally:
            reads.close()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("program", type=Path, help="inner components/site-update-NNN.pyz")
    program = parser.parse_args().program.resolve()
    with zipfile.ZipFile(program) as bundle:
        revision = json.loads(bundle.read("site-release.json"))["revision"]
    sys.path.insert(0, str(program) + "/payload/runq")
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        print(json.dumps(dict(revision=revision, sessions=32, healthy=replay(root / "healthy", revision, False),
                              one_unreadable_receipt=replay(root / "unreadable", revision, True))))
