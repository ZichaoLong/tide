#!/usr/bin/env python3
"""Replay simultaneous or staggered offers through the actual runq in one field release."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import threading
import time
import zipfile


def run(bundle, count, read_ms, spread, timeout, churn):
    with zipfile.ZipFile(bundle) as z:
        revision = json.loads(z.read("site-release.json"))["revision"]
    sys.path.insert(0, str(bundle.resolve()) + "/payload/runq")
    from runqlib import container
    from runqlib.shared_io import atomic_json
    from runqlib.simulation import build_node
    from runqlib.work_authority import Authority, singleton
    from runqlib.work_ledger import Journal
    workers = [f"{i+1:032x}" for i in range(count)]
    widths = {k: (1, 2, 4, 8)[i % 4] for i, k in enumerate(workers)}
    tasks = [dict(id="work-" + k, allow_from_start=True, priority=9 if i % 8 == 0 else 0,
                  variants=[dict(id="v", backend="npu", chips=widths[k], threads=1, ram_mib=1,
                                 hbm_mib=1, labels={"width": str(widths[k])}, argv=["true"])])
             for i, k in enumerate(workers)]
    with tempfile.TemporaryDirectory() as temp:
        state = Path(temp) / "state"
        os.environ["RUNQ_AUTHORITY_HOME"] = str(Path(temp) / "host")
        journal = Journal(state, dict(id="field", schema="runq.workload.v1", rolling=True,
                                      lease_seconds=max(120, timeout), tasks=tasks))
        reader = Journal(state)
        box = state / "authority"
        envelopes = {}
        replacements = {}
        reported = set()
        observed = set()
        never_reported = 0
        def post(k, rec):
            atomic_json(box/"workers"/(k+".json"), dict(rec, id=k))
            reported.add(k)
        for i,k in enumerate(workers):
            node = build_node(dict(id=k, threads=widths[k], ram_mib=128, chips=[128]*widths[k]))
            envelopes[k] = dict(node, idle=300, endpoint=k, start_fence=1, protocol=2, charged_jobs=[],
                                labels={"width": str(widths[k])}, seq=1)
            if churn and i % 4 == 0:
                old, middle = (f"{count*factor+i+1:032x}" for factor in (1, 2))
                replacements[k] = (old, middle)
                if i % 8 == 0:
                    never_reported += 1
                else:
                    post(old, dict(envelopes[k], threads=0))
            else:
                post(k, envelopes[k])

        inspect = container.read_json
        seen = set()
        def delayed(path):
            rec = inspect(path)
            if path.parent == box/"workers":
                time.sleep(read_ms / 1000)
                if rec:
                    observed.add(rec["id"])
                if rec and rec.get("seq", 0) > 1 and not rec.get("stopped") and rec["id"] in widths:
                    seen.add(rec["id"])
            return rec
        done = threading.Event()
        class EndReplay(Exception):
            pass
        def stop():
            if done.is_set():
                raise EndReplay
        with singleton(state), ThreadPoolExecutor(max_workers=1) as pool:
            server = Authority(journal)
            with journal.scheduling_turn():
                server.tick()
            observed.update(reported)  # Synchronous first enrollment just completed.
            container.read_json = delayed
            if revision >= 3:
                from runqlib import work_poll
                work_poll.read_json = delayed
            def serve():
                try:
                    server.serve(check=stop)
                except EndReplay:
                    pass
            published, grants, started = {}, {}, {}
            first_grant_reads = None
            entered = set()
            heartbeat = {}
            begin = time.monotonic()
            future = pool.submit(serve)
            try:
                while len(started) < count:
                    now = time.monotonic()
                    if future.done():
                        future.result()
                        raise RuntimeError("coordinator stopped")
                    if now - begin > timeout:
                        raise AssertionError(f"coverage {len(grants)} grants, {len(started)}/{count} starts")
                    for i,k in enumerate(workers):
                        arrival = spread*i/max(1,count-1)
                        if k in replacements and k not in entered and now-begin >= arrival/2:
                            old, middle = replacements[k]
                            if old in reported and i % 12:
                                post(old, dict(stopped=True, seq=3))
                            post(middle, dict(envelopes[k], threads=0))
                            entered.add(k)
                        if k not in published and now-begin >= arrival:
                            env = envelopes[k]
                            env["seq"] += 1
                            if k in replacements:
                                _, middle = replacements[k]
                                if i % 12:
                                    post(middle, dict(stopped=True, seq=3))
                            post(k, env)
                            heartbeat[k] = now
                            published[k] = time.monotonic()
                        if k not in published or k in started:
                            continue
                        if churn and now - heartbeat[k] >= .75:
                            envelopes[k]["seq"] += 1
                            post(k, envelopes[k])
                            heartbeat[k] = now
                        grant = inspect(box/"grants"/(k+".json")) or {}
                        if grant.get("exit"):
                            raise AssertionError("unexpected idle exit " + k)
                        if not grant.get("tasks"):
                            continue
                        if len(grant["tasks"]) != 1:
                            raise AssertionError("double allocation on one host thread")
                        task, = grant["tasks"]
                        head = reader.get(task)
                        if head["owner"] != k or head["generation"] != 1:
                            raise AssertionError("wrong owner/generation")
                        if k not in grants:
                            grants[k] = time.monotonic()
                            if first_grant_reads is None:
                                first_grant_reads = len(seen)
                            assert len(head["parts"][0]["slots"]) == widths[k]
                            for rank in range(widths[k]):
                                atomic_json(reader.attempt(head)/"ready"/str(rank), {"rank": rank})
                        if head["state"] == "running":
                            started[k] = time.monotonic()
                    time.sleep(.015)
            finally:
                done.set()
                future.result(timeout=timeout)
                container.read_json = inspect
        def stats(when):
            vals = sorted(when[k]-published[k] for k in when)
            return [round(vals[math.ceil(.95*len(vals))-1],3),round(vals[-1],3)]
        return dict(revision=revision, sessions=count, starts=len(started), grant95_max_s=stats(grants),
                    start95_max_s=stats(started), read_ms=read_ms, spread_s=spread,
                    churn=churn, replacement_sessions=len(replacements), never_reported=never_reported,
                    reported_unseen=len(reported-observed), eligible_unseen=len(set(workers)-observed),
                    eligible_unserved=len(set(workers)-started.keys()),
                    read_when_first_grant_seen=first_grant_reads, seconds=round(time.monotonic()-begin,3))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("bundle", type=Path)
    p.add_argument("--sessions", type=int, default=64)
    p.add_argument("--read-ms", type=float, default=20)
    p.add_argument("--spread", type=float, default=0)
    p.add_argument("--timeout", type=int, default=300)
    p.add_argument("--churn", action="store_true", help="replace a quarter of slots twice while joining")
    a = p.parse_args()
    print(json.dumps(run(a.bundle, a.sessions, a.read_ms, a.spread, a.timeout, a.churn)))
