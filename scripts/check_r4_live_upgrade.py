#!/usr/bin/env python3
"""Replay a live R4 upgrade, including a fleet collapse, through the frozen protocol clients."""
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


def seed(state, base, claimed, survivors, revision, refill=0):
    from runqlib import decision
    from runqlib.shared_io import atomic_json
    from runqlib.work_authority import singleton
    from runqlib.work_ledger import Journal
    with zipfile.ZipFile(base) as archive:
        raw = json.loads(archive.read("payload/workload.json"))
    with singleton(state):
        if (state.parent / "current").is_symlink():
            pinned = (state.parent / "current").resolve()
            sys.path.insert(0, str(pinned))
            from entry import paths, register
            flags = argparse.Namespace(state_dir=None, checkpoint_dir=None, site=None)
            resolved, site, _ = paths(flags, state.parent, initialize=True)
            assert resolved == state
            j = register(state.parent, state, site, json.loads((pinned / "identity.json").read_bytes()))
        else:
            j = Journal(state, raw)
        tasks = j.config["tasks"]
        gates = [k for k, t in tasks.items() if t["metadata"]["r4"]["stage"] in ("probe", "restore")]
        others = [k for k, t in tasks.items() if k not in gates and set(t["after"]) <= set(gates)
                  and any(v["chips"] == 1 for v in t["variants"])]
        end = 50 + claimed
        assert len(tasks) == 1114 and len(gates) == 12 and end + 5 <= min(len(others), 256)
        nodes = [envelope(i) for i in range(32)]
        grants = {n["id"]: [] for n in nodes}
        priority = [k for i, k in enumerate(others[:50]) if i % 32 >= survivors][:refill]
        if priority:
            j.revise(dict(id="fixture-priorities", base=j.revision, priorities={k: 1000 for k in priority}))
        with j.scheduling_turn():
            for k in gates:
                j.transition(j.get(k), "accepted", finished_at=time.time())
            for i, k in enumerate(others[:end+5]):
                node = nodes[i % 32]
                variant = next(v for v in tasks[k]["variants"] if v["chips"] == 1)
                parts, _ = decision.parts(variant, [dict(node, chips=[node["chips"][i // 32]])])
                assignment = dict(variant=variant["id"], start_fence=True, parts=parts)
                head = j.claim(j.get(k), node["id"], assignment)
                if i < 50:
                    j.start_group(head)
                    if k in priority:
                        from runqlib.work_ledger import checkpoint
                        source = state.parent / "sample"
                        source.write_bytes(k.encode())
                        checkpoint(j.attempt(head), 1, variant["id"], 0, 1, 7, source)
                if i >= end:
                    for _ in range(2):
                        head = j.claim(j.transition(head, "pending"), node["id"], assignment)
                    j.transition(head, "blocked", failures=3, reason="rank 0 exited 1")
                    continue
                grants[node["id"]].append(k)
                if survivors < 32 and 50 <= i < end:
                    atomic_json(j.attempt(head) / "ready/0", dict(rank=0, node=node["id"]))
        for node in nodes:
            key = node["id"]
            node["labels"]["program"] = str(revision)
            atomic_json(state / "authority/workers" / (key + ".json"), node)
            # One durable claim was committed immediately before the old coordinator died.
            names = grants[key][:-1] if key == nodes[-1]["id"] else grants[key]
            atomic_json(state / "authority/grants" / (key + ".json"),
                        dict(session=key, tasks=names, exit=False, dispatch="old"))
        atomic_json(state.parent / "fixture.json",
                    dict(prior_running=others[:50], claimed=others[50:end], blocked=others[end:end+5],
                         survivors=survivors, revision=revision, priority=priority))


def workers(state, timeout):
    from runqlib.container import read_json
    from runqlib.shared_io import atomic_json
    from runqlib.work_ledger import Journal
    from runqlib.work_checkpoint_mail import save
    fixture = read_json(state.parent / "fixture.json")
    if fixture["survivors"] < 32:
        return surviving_workers(state, timeout, fixture)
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
                node["labels"]["program"] = str(fixture["revision"])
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
                assert delays[-1] < 180, "old client saw a start after its real ready deadline"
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


def surviving_workers(state, timeout, fixture):
    """Keep 8 live mailboxes, give half the removed sessions a stop receipt, hard-kill the rest."""
    from runqlib.container import read_json
    from runqlib.shared_io import atomic_json
    from runqlib.work_ledger import Journal

    j = Journal(state)
    keep = fixture["survivors"]
    nodes = [envelope(i) for i in range(32)]
    survivors = {n["id"] for n in nodes[:keep]}
    removed = {n["id"] for n in nodes[keep:]}
    lost = {k for k in fixture["prior_running"] + fixture["claimed"] if j.get(k)["owner"] in removed}
    old_live = {k for k in fixture["claimed"] if j.get(k)["owner"] in survivors}
    returned = {}
    for k in sorted(old_live):
        head = j.get(k)
        if head["owner"] not in returned.values():
            returned[k] = head["owner"]
            folder = j.attempt(head)
            atomic_json(folder / "prelaunch-return.json", {"reason": "coordinator_start_timeout"})
            atomic_json(folder / "node-0.json", {"state": "failed", "reason": "rank 0 exited 1"})
    assert len(returned) == keep
    old_healthy = old_live - returned.keys()
    prior_live = set(fixture["prior_running"]) - lost
    started = time.monotonic()
    for n in nodes[keep::2]:
        atomic_json(state / "authority/workers" / (n["id"] + ".json"), dict(id=n["id"], stopped=True, seq=2))
    # The other half retain their last apparently live envelope; their sequence will never advance.
    seen, new_on, prepared, recovered = {}, set(), {}, set()
    reclaimed = set()
    priority = set(fixture.get("priority", []))
    extra = []
    refill_at = None
    while time.monotonic() - started < timeout:
        if priority and not extra and recovered == lost | returned.keys():
            extra = [envelope(32+i) for i in range(len(priority))]
            refill_at = time.monotonic()
        for node in nodes[:keep] + extra:
            key = node["id"]
            node["labels"]["program"] = str(fixture["revision"])
            grant = read_json(state / "authority/grants" / (key + ".json")) or {}
            assert not grant.get("exit"), "live worker was released before the remaining work"
            group_seen = {}
            for k in grant.get("tasks", []):
                head = j.get(k)
                if head.get("owner") != key or head["state"] not in {"claimed", "running"}:
                    continue
                ident = (k, head["generation"])
                if k in returned and head["generation"] == 1:
                    assert head["state"] == "claimed", "coordinator started an explicitly returned generation"
                    continue
                area = j.attempt(head)
                if head["state"] == "claimed" and ident not in prepared:
                    world = sum(max(1, len(p["slots"])) for p in head["parts"])
                    for rank in range(world):
                        atomic_json(area / "ready" / str(rank), dict(rank=rank, node=key))
                    prepared[ident] = time.monotonic()
                if head["state"] == "running":
                    group_seen[k] = head["generation"]
                    if k in old_healthy and head["generation"] == 1:
                        seen.setdefault(k, time.monotonic() - started)
                    if k not in prior_live | old_healthy:
                        new_on.add(key)
                        if k in lost or k in returned:
                            reclaimed.add(k)
            node.update(seq=node["seq"]+1, grant_seen=grant.get("dispatch"), group_seen=group_seen)
            atomic_json(state / "authority/workers" / (key + ".json"), node)
        for k in (lost | returned.keys()) - recovered:
            head = j.get(k)
            if head["generation"] > 1 or head["state"] == "pending":
                recovered.add(k)
        if (set(seen) == old_healthy and survivors <= new_on and recovered == lost | returned.keys()
                and priority <= reclaimed and all(j.get(k)["state"] == "running" for k in prior_live)):
            for k in priority:
                head = j.get(k)
                assert head["owner"] not in removed and head["generation"] > 1
                source = state / head["checkpoint"]["manifest"]
                assert head["checkpoint"]["step"] == 7 and read_json(source)["generation"] == 1
                assert (source.parent / read_json(source)["ranks"][0]["sha256"]).read_bytes() == k.encode()
            assert all(j.get(k)["state"] == "blocked" for k in fixture["blocked"])
            # Only the surviving processes can receive new grants. No dead generation acquired a start.
            for k in lost:
                hist = [read_json(j.file(k, v)) for v in range(1, j.get(k)["revision"] + 1)]
                if k in fixture["claimed"]:
                    assert not any(h and h["generation"] == 1 and h["state"] == "running" for h in hist)
            assert max(seen.values()) < 180
            atomic_json(state.parent / "passed.json", dict(survivors=keep, stopped=len(nodes[keep::2]),
                        silent=len(nodes[keep+1::2]), lost_generations_recovered=len(lost),
                        returned_recovered=len(returned), fresh_grants_started_on=len(new_on),
                        healthy_old_starts=len(seen), last_healthy_start_s=round(max(seen.values()), 2),
                        reassigned_started=len(reclaimed), prior_live_running=len(prior_live),
                        recovered_priority_started=len(priority),
                        refill_to_priority_s=round(time.monotonic()-refill_at, 2) if refill_at else None,
                        loss_and_recovery_s=round(time.monotonic()-started, 2), blocked_preserved=5))
            return
        time.sleep(.25)
    raise TimeoutError(f"survivors {len(new_on)}/{keep} healthy {len(seen)}/{len(old_healthy)} "
                       f"recovered {len(recovered)}/{len(lost) + len(returned)}")


def exercise(args):
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        os.environ["RUNQ_AUTHORITY_HOME"] = str(tmp / "identity")
        root = tmp / "site" if args.field_maintenance else tmp
        if args.field_maintenance:
            subprocess.run([sys.executable, args.program, "--base", args.base, "--root", root],
                           check=True, stdout=subprocess.DEVNULL)
        state = root / "state"
        child = [sys.executable, "-B", str(Path(__file__).resolve())]
        with zipfile.ZipFile(args.previous) as z:
            previous_revision = json.loads(z.read("site-release.json"))["revision"]
        with zipfile.ZipFile(args.program) as z:
            revision = json.loads(z.read("site-release.json"))["revision"]
        subprocess.run([*child, "seed", str(args.previous), str(state), str(args.base),
                        str(args.claims), str(args.survivors), str(previous_revision), str(args.refill)], check=True)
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
        # Include negative lookups and disk reads in the *writer*, which a delay on report
        # polling alone misses. Worker clients remain on the fast side of the mount.
        import runqlib.container as container
        from runqlib import work_checkpoint_mail, work_controller, work_ledger, work_view
        def metadata_read(path):
            time.sleep(args.metadata_ms / 1000)
            return read_json(path)
        if args.metadata_ms:
            for module in (container, work_checkpoint_mail, work_controller, work_ledger, work_view):
                module.read_json = metadata_read
        original_start = j.start_group
        def delayed_start(head):
            time.sleep(args.commit_ms / 1000)
            return original_start(head)
        j.start_group = delayed_start
        worker = subprocess.Popen([*child, "workers", str(args.previous), str(state), str(args.timeout)])
        class Done(Exception):
            pass
        max_permits = 0
        frontier = maintenance = hints = None
        maintenance_calls = 0
        if args.field_maintenance:
            sys.path.insert(0, str((root / "current").resolve()))
            from decisions import ScientificReader
            from entry import diagnostic_queue
            from field_status import collect_events, collect_failures, maintain
            frontier = ScientificReader()
            def maintenance():
                nonlocal maintenance_calls
                maintenance_calls += 1
                collect_events(state)
                collect_failures(state)
                return maintain(root, state, j, diagnostic_queue, science_reader=frontier)
        deadline = time.monotonic() + args.timeout + 10
        def check():
            nonlocal max_permits
            permits = len(list((state / "authority/io/permits").glob("*.json")))
            max_permits = max(max_permits, permits)
            assert permits <= (32 if revision >= 7 else 4)
            if worker.poll() is not None:
                raise Done
            if time.monotonic() >= deadline:
                raise TimeoutError("timed out waiting for old rank and checkpoint receipts")
        try:
            with singleton(state):
                options = dict(checkpoint_slots=32, checkpoint_workers=16) if revision >= 7 else {}
                if args.field_maintenance and revision >= 9:
                    from entry import rolling_authority
                    from r4_dispatch import Hints
                    Authority = rolling_authority(Authority)
                    options["hints"] = hints = Hints(j, root)
                manager = Authority(j, revision=revision, **options)
                manager.tick(startup=True)
                try:
                    manager.serve(maintenance=maintenance, check=check)
                except Done:
                    pass
            assert worker.returncode == 0, f"003 worker fixture exited {worker.returncode}"
            result = read_json(root / "passed.json")
            info = read_json(state / "authority/status.json")
            if args.field_maintenance:
                assert maintenance_calls >= 2 and (state / "site-brief.json").exists()
                assert (state / "r4-decision-index.json").exists()
            print(json.dumps(dict(result, task_count=len(j.config["tasks"]), sessions=32, chips_per_session=8,
                                  claims=args.claims, previous=previous_revision, revision=revision,
                                  read_ms=args.read_ms, writer_json_read_ms=args.metadata_ms,
                                  commit_ms=args.commit_ms, max_permits=max_permits, maintenance_calls=maintenance_calls,
                                  poll_p95_max_s=info["poll_s"], writer_revisit_p95_max_s=info["writer_revisit_s"])))
        finally:
            if worker.poll() is None:
                worker.kill()
            worker.wait()
            if frontier is not None:
                frontier.close()
            if hints is not None:
                hints.close()


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] in ("seed", "workers"):
        runq(Path(sys.argv[2]))
        if sys.argv[1] == "seed":
            seed(Path(sys.argv[3]), Path(sys.argv[4]), *map(int, sys.argv[5:9]))
        else:
            workers(Path(sys.argv[3]), int(sys.argv[4]))
    else:
        p = argparse.ArgumentParser(description=__doc__)
        for key in ("base", "previous", "program"):
            p.add_argument(key, type=Path)
        p.add_argument("--read-ms", type=int, default=40)
        p.add_argument("--commit-ms", type=int, default=2400)
        p.add_argument("--metadata-ms", type=int, default=0)
        p.add_argument("--field-maintenance", action="store_true", help="run the shipped site status and scientific maintenance")
        p.add_argument("--claims", type=int, choices=range(16, 202), metavar="16..201", default=83)
        p.add_argument("--survivors", type=int, choices=(8, 32), default=32)
        p.add_argument("--refill", type=int, choices=(0, 4, 8), default=0,
                       help="mark four or eight lost trajectories urgent and offer replacement sessions")
        p.add_argument("--timeout", type=int, default=360)
        exercise(p.parse_args())
