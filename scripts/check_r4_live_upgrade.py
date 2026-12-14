#!/usr/bin/env python3
"""Replay the 003 live backlog on the real R4 task graph with protocol clients and bounded I/O delays."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import zipfile


def runq(program):
    sys.path.insert(0, str(program.resolve()) + "/payload/runq")


def envelope(i):
    from runqlib.simulation import build_node
    key = f"{i + 1:032x}"
    node = build_node(dict(id=key, threads=96, ram_mib=262144, chips=[65536] * 8))
    return dict(node, seq=1, idle=300, start_fence=1, endpoint=key, protocol=2, charged_jobs=[],
                labels={"program": "3", "release_picker": "1", "chip_model": "910B1"})


def seed(state, base):
    from runqlib import decision
    from runqlib.shared_io import atomic_json
    from runqlib.work_authority import singleton
    from runqlib.work_ledger import Journal
    with zipfile.ZipFile(base) as archive:
        raw = json.loads(archive.read("payload/workload.json"))
    with singleton(state):
        j = Journal(state, raw)
        tasks = j.config["tasks"]
        gates = [k for k, t in tasks.items() if t["metadata"]["r4"]["stage"] in ("probe", "restore")]
        others = [k for k, t in tasks.items() if k not in gates and set(t["after"]) <= set(gates)
                  and any(v["chips"] == 1 for v in t["variants"])]
        assert len(tasks) == 1114 and len(gates) == 12 and len(others) >= 138
        nodes = [envelope(i) for i in range(32)]
        grants = {n["id"]: [] for n in nodes}
        with j.scheduling_turn():
            for k in gates:
                j.transition(j.get(k), "accepted", finished_at=time.time())
            for i, k in enumerate(others[:138]):
                node = nodes[i % 32]
                variant = next(v for v in tasks[k]["variants"] if v["chips"] == 1)
                parts, _ = decision.parts(variant, [dict(node, chips=[node["chips"][i // 32]])])
                assignment = dict(variant=variant["id"], start_fence=True, parts=parts)
                head = j.claim(j.get(k), node["id"], assignment)
                if i < 50:
                    j.start_group(head)
                if i >= 133:
                    for _ in range(2):
                        head = j.claim(j.transition(head, "pending"), node["id"], assignment)
                    j.transition(head, "blocked", failures=3, reason="rank 0 exited 1")
                    continue
                grants[node["id"]].append(k)
        for node in nodes:
            key = node["id"]
            atomic_json(state / "authority/workers" / (key + ".json"), node)
            # One durable claim was committed immediately before the old coordinator died.
            names = grants[key][:-1] if key == nodes[-1]["id"] else grants[key]
            atomic_json(state / "authority/grants" / (key + ".json"),
                        dict(session=key, tasks=names, exit=False, dispatch="old"))
        atomic_json(state.parent / "fixture.json",
                    dict(prior_running=others[:50], claimed=others[50:133], blocked=others[133:138]))


def workers(state, timeout):
    from runqlib.container import read_json
    from runqlib.shared_io import atomic_json
    from runqlib.work_ledger import Journal
    from runqlib.work_checkpoint_mail import save
    fixture = read_json(state.parent / "fixture.json")
    owned = set(fixture["claimed"])
    # These are actual 003 checkpoint uploaders. Device computation is represented by receipts.
    to_save = set(fixture["prior_running"][:8])
    received, waiting = {}, {}
    pool = ThreadPoolExecutor(max_workers=8)
    def upload(k):
        j = Journal.for_rank(state, k)
        claim = j.get(k)
        return save(j, claim, 0, 1, 7, writer=lambda f: f.write(k.encode()), pin=False, yield_back=False)
    checkpoints = {k: pool.submit(upload, k) for k in to_save}
    reader = Journal(state)
    nodes = [envelope(i) for i in range(32)]
    started = time.monotonic()
    try:
        while time.monotonic() - started < timeout:
            now = time.monotonic()
            for node in nodes:
                key = node["id"]
                grant = read_json(state / "authority/grants" / (key + ".json")) or {}
                assert not grant.get("exit"), "live worker was released during the backlog"
                seen = {}
                for k in grant.get("tasks", []):
                    if k not in owned and k not in to_save:
                        continue
                    head = reader.get(k)
                    assert (head["owner"], head["generation"]) == (key, 1)
                    if head["state"] == "claimed" and k not in waiting:
                        atomic_json(reader.attempt(head) / "ready/0", dict(rank=0, node=key))
                        waiting[k] = time.monotonic()
                    if head["state"] == "running":
                        seen[k] = 1
                        if k in waiting and k not in received:
                            received[k] = time.monotonic() - waiting[k]
                node.update(seq=node["seq"] + 1, grant_seen=grant.get("dispatch"), group_seen=seen)
                atomic_json(state / "authority/workers" / (key + ".json"), node)
            if len(received) == len(owned) and all(f.done() for f in checkpoints.values()):
                assert all(f.result()["complete"] for f in checkpoints.values())
                assert all((reader.attempt(reader.get(k)) / "checkpoints/7/complete.json").exists() for k in to_save)
                assert all(reader.get(k)["state"] == "running" for k in fixture["prior_running"])
                assert all(reader.get(k)["state"] == "blocked" for k in fixture["blocked"])
                delays = sorted(received.values())
                atomic_json(state.parent / "passed.json", dict(old_running=50, starts=len(received),
                            ready_to_visible_start_p95_max_s=[round(delays[(95 * len(delays)-1)//100], 2), round(delays[-1],2)],
                            checkpoints_recovered=len(checkpoints), blocked_preserved=5))
                return
            if any(k not in received and now - t > 180 for k, t in waiting.items()):
                raise AssertionError("an old rank reached its unchanged 180-second ready deadline")
            time.sleep(.15)
        raise TimeoutError(f"{len(received)}/{len(owned)} started")
    finally:
        pool.shutdown()


def exercise(args):
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        os.environ["RUNQ_AUTHORITY_HOME"] = str(tmp / "identity")
        state = tmp / "state"
        child = [sys.executable, "-B", str(Path(__file__).resolve())]
        subprocess.run([*child, "seed", str(args.previous), str(state), str(args.base)], check=True)
        runq(args.program)
        from runqlib.container import read_json
        from runqlib.work_authority import Authority, singleton
        from runqlib.work_ledger import Journal
        from runqlib.work_poll import ReportPoller, ReadyReads
        original_read, original_ready = ReportPoller.read, ReadyReads.inspect
        def delayed_read(self, key):
            time.sleep(args.read_ms / 1000)
            return original_read(self, key)
        def delayed_ready(folder, world):
            time.sleep(args.read_ms / 1000)
            return original_ready(folder, world)
        ReportPoller.read = delayed_read
        ReadyReads.inspect = staticmethod(delayed_ready)
        j = Journal(state)
        original_start = j.start_group
        def delayed_start(head):
            time.sleep(args.commit_ms / 1000)
            return original_start(head)
        j.start_group = delayed_start
        worker = subprocess.Popen([*child, "workers", str(args.previous), str(state), str(args.timeout)])
        class Done(Exception):
            pass
        max_permits = 0
        deadline = time.monotonic() + args.timeout + 10
        def check():
            nonlocal max_permits
            permits = len(list((state / "authority/io/permits").glob("*.json")))
            max_permits = max(max_permits, permits)
            assert permits <= 4
            if worker.poll() is not None:
                raise Done
            if time.monotonic() >= deadline:
                raise TimeoutError("timed out waiting for old rank and checkpoint receipts")
        try:
            with singleton(state):
                manager = Authority(j, revision=4)
                manager.tick(startup=True)
                try:
                    manager.serve(check=check)
                except Done:
                    pass
            assert worker.returncode == 0, f"003 worker fixture exited {worker.returncode}"
            result = read_json(tmp / "passed.json")
            info = read_json(state / "authority/status.json")
            print(json.dumps(dict(result, task_count=len(j.config["tasks"]), sessions=32, chips_per_session=8,
                                  read_ms=args.read_ms, commit_ms=args.commit_ms, max_permits=max_permits,
                                  poll_p95_max_s=info["poll_s"], writer_revisit_p95_max_s=info["writer_revisit_s"])))
        finally:
            if worker.poll() is None:
                worker.kill()
            worker.wait()


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] in ("seed", "workers"):
        runq(Path(sys.argv[2]))
        if sys.argv[1] == "seed":
            seed(Path(sys.argv[3]), Path(sys.argv[4]))
        else:
            workers(Path(sys.argv[3]), int(sys.argv[4]))
    else:
        p = argparse.ArgumentParser(description=__doc__)
        for key in ("base", "previous", "program"):
            p.add_argument(key, type=Path)
        p.add_argument("--read-ms", type=int, default=40)
        p.add_argument("--commit-ms", type=int, default=2400)
        p.add_argument("--timeout", type=int, default=210)
        exercise(p.parse_args())
