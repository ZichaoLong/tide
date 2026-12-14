#!/usr/bin/env python3
"""Exercise the frozen R4 dependency graph with virtual devices and fixture-only rank receipts."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import time
import zipfile


def run(base, program, count, timeout):
    with zipfile.ZipFile(base) as z:
        spec = json.loads(z.read("payload/workload.json"))
    sys.path.insert(0, str(program.resolve()) + "/payload/runq")
    from runqlib.container import read_json
    from runqlib.shared_io import atomic_json
    from runqlib.simulation import build_node
    from runqlib.work_authority import Authority, singleton
    from runqlib.work_ledger import Journal
    stages = {t["id"]: t["metadata"]["r4"]["stage"] for t in spec["tasks"]}
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)/"batch"
        os.environ["RUNQ_AUTHORITY_HOME"] = str(Path(tmp)/"host")
        j = Journal(root, spec)
        reader = Journal(root)
        box = root/"authority"
        envelopes = {}
        for i in range(count):
            key = f"{i+1:032x}"
            width = (1, 2, 4, 8)[i % 4]
            node = build_node(dict(id=key, threads=width*4, ram_mib=width*32768, chips=[65536]*width))
            envelopes[key] = dict(node, id=key, seq=1, idle=300, start_fence=1, endpoint=key, protocol=2,
                                  charged_jobs=[], labels={"chip_model":"910B1","chip_capacity_mib":"65536"})
            atomic_json(box/"workers"/(key+".json"), envelopes[key])
        halt = threading.Event()
        class EndReplay(Exception):
            pass
        def stop():
            if halt.is_set():
                raise EndReplay
        with singleton(root), ThreadPoolExecutor(max_workers=1) as pool:
            server = Authority(j)
            with j.scheduling_turn():
                server.tick()
            def serve():
                try:
                    server.serve(check=stop)
                except EndReplay:
                    pass
            future = pool.submit(serve)
            prepared, finished, opened = set(), set(), set()
            first_gate = first_bulk = None
            begin = time.monotonic()
            next_pulse = 0
            granted = {}
            try:
                while True:
                    if future.done():
                        future.result()
                    now = time.monotonic()
                    if now - begin > timeout:
                        raise AssertionError(f"timeout: {len(finished)} probe/restore, {len(opened)}/{count} bulk")
                    if now >= next_pulse:
                        for k, env in envelopes.items():
                            grant = read_json(box/"grants"/(k+".json")) or {}
                            granted[k] = set(grant.get("tasks", []))
                            assert not grant.get("exit"), "worker lost while R4 gates were open"
                            env.update(seq=env["seq"]+1, grant_seen=grant.get("dispatch"))
                            atomic_json(box/"workers"/(k+".json"), env)
                        next_pulse = now+2
                    states = reader.refresh()
                    for name, head in list(states.items()):
                        stage = stages[name]
                        if name not in granted.get(head.get("owner"), ()):
                            continue
                        if head["state"] not in ("running", "claimed"):
                            continue
                        if stage not in ("probe", "restore"):
                            if first_gate is None:
                                raise AssertionError("bulk work before any restored gate")
                            if head["state"] == "running":
                                opened.add(head["owner"])
                                if first_bulk is None:
                                    first_bulk = now-begin
                        if name not in prepared:
                            for rank in range(len(head["parts"][0]["slots"])):
                                atomic_json(reader.attempt(head)/"ready"/str(rank), {"rank":rank})
                            prepared.add(name)
                        if head["state"] == "running" and stage in ("probe", "restore") and name not in finished:
                            atomic_json(reader.attempt(head)/"node-0.json", dict(state="completed"))
                            finished.add(name)
                            if stage == "restore" and first_gate is None:
                                first_gate = now-begin
                    accepted = Counter(stages[k] for k,h in states.items() if h["state"] == "accepted")
                    if accepted["probe"] == accepted["restore"] == 6 and len(opened) == count:
                        break
                    time.sleep(.1)
            finally:
                halt.set()
                future.result(timeout=timeout)
        return dict(batch=spec["id"], tasks=len(stages), simulated_sessions=count, bulk_started_on=len(opened),
                    probe=accepted["probe"], restore=accepted["restore"], first_restore_s=round(first_gate,2),
                    first_bulk_start_s=round(first_bulk,2), seconds=round(time.monotonic()-begin,2),
                    evidence="dispatch and fencing only; synthetic rank receipts")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base",type=Path)
    p.add_argument("program",type=Path)
    p.add_argument("--sessions",type=int,default=64)
    p.add_argument("--timeout",type=int,default=600)
    a = p.parse_args()
    print(json.dumps(run(a.base,a.program,a.sessions,a.timeout)))
