"""Replay the field fault inputs against the delivered 002 code in a fresh interpreter."""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import zipfile


FROZEN = "6d687e8ed13a26301a32cfd1cc38e4658d8ae574ed6c58a2f3bfc3ee1b124026"


def replay(bundle, root):
    actual = hashlib.sha256(bundle.read_bytes()).hexdigest()
    with zipfile.ZipFile(bundle) as z:
        revision = json.loads(z.read("site-release.json"))["revision"]
    if revision == 2:
        assert actual == FROZEN
    else:
        release = bundle.parent.parent if bundle.parent.name == "components" else bundle.parent
        receipt = json.loads((release / "release.json").read_bytes())
        assert revision in (3, 4) and receipt["revision"] == revision
        assert actual == receipt["files"][bundle.relative_to(release).as_posix()]["sha256"]
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    sys.path.insert(0, str(bundle) + "/payload/runq")
    from scripts.bench_efs import field_trace
    from runqlib.container import read_json
    from runqlib.shared_io import atomic_json
    from runqlib.simulation import build_node
    from runqlib.work_authority import Authority, singleton
    from runqlib.work_checkpoint_mail import service
    from runqlib.work_ledger import Journal, Pulses, checkpoint, copy_shard

    os.environ["RUNQ_AUTHORITY_HOME"] = str(root / "identity")
    trace = field_trace("fault", 8, 60.)
    rows = trace["sessions"]
    outcomes = {}
    for row in (r for r in rows if r.get("cut") or r.get("pause") or r.get("death") == "stop"):
        phase = row.get("cut") or ("pause" if "pause" in row else "stop")
        # Stable platform slot; each incarnation has its own real 002 session id.
        following = next((r for r in rows if r["slot"] == row["slot"] and r["gen"] == row["gen"] + 1), None)
        node = hashlib.sha256(row["sid"].encode()).hexdigest()[:32]
        world = row["ranks"]
        variant = dict(id="fixture", backend="npu", chips=world, threads=1, ram_mib=1, hbm_mib=1, argv=["true"])
        state = root / phase
        j = Journal(state, dict(schema="runq.workload.v1", id="field", rolling=True, io_slots=1,
                    tasks=[dict(id=k, variants=[variant], priority=p, restart="checkpoint",
                                allow_from_start=True, checkpoint_keep=2) for k, p in (("normal", 0), ("urgent", 9))]))
        clock = [0.]

        def announce(session, seq, stopped=False):
            report = build_node(dict(id=session, threads=world, ram_mib=128, chips=[128] * world))
            atomic_json(state / "authority/workers" / (session + ".json"),
                        dict(report, seq=seq, protocol=2, stopped=stopped, idle=300, labels={},
                             endpoint=session, start_fence=1, charged_jobs=[]))

        def tick():
            with j.scheduling_turn():
                server.tick()

        def set_clock(session):
            server.controller(session).pulses = Pulses(lambda: clock[0])

        with singleton(state):
            server = Authority(j)
            server.pulses = Pulses(lambda: clock[0])
            announce(node, 1)
            tick()
            assert j.get("urgent")["state"] == "pending"  # Enrollment requires a second sequence.
            set_clock(node)
            old = None
            if phase != "before_grant":
                announce(node, 2)
                tick()
                old = j.get("urgent")
                assert (old["owner"], old["generation"], old["state"]) == (node, 1, "claimed")
                assert j.get("normal")["state"] == "pending"  # Both fit separately; priority wins.
                folder = j.attempt(old)
                if phase == "pause":
                    clock[0] += row["pause"][1] - row["pause"][0]
                    tick()
                    announce(node, 3)
                    tick()
                    assert j.get("urgent") == old
                    outcomes[phase] = "same session and generation"
                    continue
                if phase in ("after_ready", "after_start"):
                    for rank in range(world - 1):
                        atomic_json(folder / "ready" / str(rank), {})
                    tick()
                    assert j.get("urgent")["state"] == "claimed"
                    atomic_json(folder / "ready" / str(world - 1), {})
                    if phase == "after_start":
                        tick()
                        old = j.get("urgent")
                        assert old["state"] == "running"
                        blob = root / "rank-blob"
                        for rank in range(world):
                            blob.write_bytes(bytes([rank]))
                            cp = checkpoint(folder, 1, "fixture", rank, world, 5, blob, keep=2)
                            assert cp["complete"] == (rank == world - 1)
                        assert not checkpoint(folder, 1, "fixture", 0, world, 6, blob, keep=2)["complete"]
                        box = state / "authority/io"
                        req = dict(task="urgent", generation=1, owner=node, rank=1, step=6, pin=False, vote=False)
                        atomic_json(box / "pending/old.json", req)
                        service(j)
                        assert (box / "permits/old.json").is_file()
                if phase == "stop":
                    announce(node, 3, stopped=True)

            clock[0] += j.config["lease_seconds"] + 1
            tick()
            if old:
                # First expiry removes the report. Reconciliation grants a fresh missing-peer lease.
                assert j.get("urgent")["state"] == old["state"]
            clock[0] += j.config["lease_seconds"] + 1
            tick()
            assert j.get("urgent")["state"] == "pending"
            replacement = hashlib.sha256(following["sid"].encode()).hexdigest()[:32]
            announce(replacement, 1)
            tick()
            announce(replacement, 2)
            tick()
            new = j.get("urgent")
            assert (new["owner"], new["generation"]) == (replacement, 2 if old else 1)
            if phase == "after_start":
                assert new["checkpoint"]["step"] == 5
                atomic_json(box / "uploaded/old.json", copy_shard(folder, 1, 6, blob))
                service(Journal(state))
                assert "fenced" in read_json(box / "answers/old.json")["error"]
                assert not (folder / "checkpoints/6/complete.json").exists()
            if old:
                atomic_json(folder / "node-0.json", dict(state="completed"))
                announce(node, 4)
                tick()
                assert j.get("urgent") == new and not j.start_group(old)
                assert j.transition(old, "accepted") is None
                assert read_json(state / "authority/grants" / (node + ".json"))["exit"]
            for rank in range(world):
                atomic_json(j.attempt(new) / "ready" / str(rank), {})
            tick()
            assert j.get("urgent")["state"] == "running"
            atomic_json(j.attempt(new) / "node-0.json", dict(state="completed"))
            tick()
            assert j.get("urgent")["state"] == "accepted"
            outcomes[phase] = dict(accepted_generation=new["generation"],
                                   restored_step=(new.get("checkpoint") or {}).get("step"))
    assert set(outcomes) == {"before_grant", "after_ready", "after_start", "pause", "stop"}
    print(json.dumps(dict(bundle=actual, revision=revision, source="CPU replay with virtual inventory", outcomes=outcomes)))


def test_frozen_authority_field_faults(tmp_path):
    import pytest

    default = Path.home() / "Downloads/tide-r4-f0589ec0de92-002/site-update-002.pyz"
    bundle = Path(os.environ.get("TIDE_R4_002_PYZ", default)).resolve()
    if not bundle.exists():
        if "TIDE_R4_002_PYZ" in os.environ:
            pytest.fail("找不到指定的 002 发布包 " + str(bundle))
        pytest.skip("设 TIDE_R4_002_PYZ 可复核原 002 发布包")
    result = subprocess.run([sys.executable, "-I", __file__, str(bundle), str(tmp_path)],
                            text=True, capture_output=True, timeout=60)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["outcomes"]["after_start"] == dict(accepted_generation=2, restored_step=5)


if __name__ == "__main__":
    replay(Path(sys.argv[1]), Path(sys.argv[2]))
