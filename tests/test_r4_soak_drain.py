from collections import Counter
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import struct
from types import SimpleNamespace

import pytest


@pytest.fixture
def watch(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from check_r4_soak import DrainWatch

    return DrainWatch(21600)


def test_acceptances_extend_drain_beyond_twenty_minutes(watch):
    # Time since six-hour mark. There was still real progress on either side of the old cutoff.
    for now, accepted in [(0, 3272), (600, 3401), (1087, 3442), (1203, 3452), (1300, 3462)]:
        watch.check(now, Counter(accepted=accepted, running=3462 - accepted))


def test_heartbeat_and_reassignment_do_not_mask_stall(watch):
    watch.check(0, Counter(accepted=3452, running=10))
    watch.check(1199, Counter(accepted=3452, pending=10))
    with pytest.raises(TimeoutError, match="no new acceptance"):
        watch.check(1200, Counter(accepted=3452, claimed=10))


def test_last_acceptance_does_not_mask_stuck_io(watch):
    watch.check(0, Counter(accepted=3461))
    watch.check(1100, Counter(accepted=3462))
    with pytest.raises(TimeoutError, match="no new acceptance"):
        watch.check(2300, Counter(accepted=3462))


@pytest.mark.parametrize("group", [False, True])
def test_synthetic_rank_republishes_an_already_finished_endpoint(tmp_path, monkeypatch, group):
    cli = os.getenv("R4_TEST_RUNQ") or shutil.which("runq")
    if not cli:
        pytest.skip("needs the same runq modules as the soak")
    monkeypatch.syspath_prepend(str(Path(cli).resolve().parent))
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from r4_soak_rank import expected, train
    from runqlib import work_checkpoint_mail
    from runqlib.work_ledger import Journal

    task, step = "endpoint", 8
    value = expected(task, 0, step)
    blob = struct.pack(">I32s", step, bytes.fromhex(value))
    sha = hashlib.sha256(blob).hexdigest()
    (tmp_path / sha).write_bytes(blob)
    manifest = tmp_path / "complete.json"
    manifest.write_text(json.dumps(dict(step=step, ranks=[dict(rank=0, sha256=sha, bytes=len(blob))])))
    area = tmp_path / "gen-2"
    area.mkdir()
    for k, v in dict(TASK=task, RANK=0, WORLD_SIZE=1, GENERATION=2, ATTEMPT_DIR=area,
                     WORKLOAD=tmp_path, RESUME_MANIFEST=manifest).items():
        monkeypatch.setenv("RUNQ_" + k, str(v))
    journal = SimpleNamespace(get=lambda key: dict(generation=2, owner="new"))
    monkeypatch.setattr(Journal, "for_rank", lambda directory, key: journal)
    writes = []

    def save(j, head, rank, world, point, *, writer, **kwargs):
        assert kwargs.get("mode", "coordinator") == ("group" if group else "coordinator")
        buf = io.BytesIO()
        writer(buf)
        writes.append((head["generation"], rank, world, point, buf.getvalue()))
        if group:
            return dict(complete=True, step=point, timing=dict(write=.01))

    monkeypatch.setattr(work_checkpoint_mail, "save", save)
    train(step, 0, len(blob), group=group)
    assert writes == [(2, 0, 1, step, blob)]
    result = json.loads((area / "result-0.json").read_bytes())
    if group:
        measurement, = result.pop("group_saves")
        assert measurement["step"] == step and measurement["write"] == .01
        assert measurement["seconds"] > 0
    assert result == dict(step=step, value=value, resumed=step, generation=2)


def test_soak_capacity_and_release_settings(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from check_r4_soak import io_options
    from report_r4_soak import capacity

    assert io_options({"revision": 6}) == {}
    assert io_options({"revision": 7}) == dict(checkpoint_slots=32, checkpoint_workers=16)
    events = [
        dict(event="allocate", allocation=1, slot=0, elapsed_s=0),
        dict(event="allocate", allocation=2, slot=3, elapsed_s=1),
        dict(event="hard_preempt", allocation=2, why="fleet", elapsed_s=3),
        dict(event="allocate", allocation=3, slot=3, elapsed_s=6),
        dict(event="allocate", allocation=4, slot=4, elapsed_s=7),
    ]
    assert capacity(events, 2) == (8, {2:3})
    assert capacity(events, 10) == (8*6 + 3, {2:3})
    assert capacity(events, 10, relay=True) == (3, {2:3})
