"""Filesystem races are exercised with separate local processes, including on a mounted NFS."""

import errno
import hashlib
import multiprocessing as mp
import os
from pathlib import Path
import signal
import sys
import tempfile

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
from r3_efs.assets import read
from r3_efs.ledger import Ledger, bind, preserve, publish, shard_map
from tide_efs import configure


@pytest.fixture
def shared():
    with tempfile.TemporaryDirectory(dir=os.getenv("TIDE_TEST_SHARED")) as directory:
        yield Path(directory)


def compete(path, i, barrier, results):
    l = Ledger(path, str(i))
    l.heartbeat()
    barrier.wait(timeout=15)
    c = l.claim("native/model-a", 1)
    if c:
        assert l.decide(c, "completed", product={"worker": i})
    results.put(c is not None)


def test_one_complete_claim(shared):
    ctx = mp.get_context("spawn")
    n = 8
    gate = ctx.Barrier(n)
    out = ctx.Queue()
    children = [ctx.Process(target=compete, args=(shared, i, gate, out)) for i in range(n)]
    for p in children:
        p.start()
    votes = [out.get(timeout=30) for _ in children]
    for p in children:
        p.join(15)
        assert p.exitcode == 0
    assert sum(votes) == 1
    _, receipt, _ = Ledger(shared, "read").inspect("native/model-a")
    assert receipt["owner"] == str(receipt["product"]["worker"])


def incomplete_write(path, pipe):
    l = Ledger(path, "first")
    l.heartbeat()
    c = l.claim("segment", 1)
    area = path / c.token
    publish(area / "ranks.json", {"tokens": 100, "ranks": [1, 2]})
    with (area / "partial.tmp").open("wb") as target:
        target.write(b"half-written")
        target.flush()
        pipe.send(c)
        signal.pause()


def test_kill_restart_and_late_commit(shared):
    ctx = mp.get_context("spawn")
    recv, send = ctx.Pipe(duplex=False)
    p = ctx.Process(target=incomplete_write, args=(shared, send))
    p.start()
    assert recv.poll(20)
    old = recv.recv()
    os.kill(p.pid, signal.SIGKILL)
    p.join(15)
    assert p.exitcode == -signal.SIGKILL
    # Another process can mount the same bytes at a different pathname.
    with tempfile.TemporaryDirectory() as mount:
        alias = Path(mount) / "volume"
        alias.symlink_to(shared, target_is_directory=True)
        now = [0.0]
        l = Ledger(alias, "replacement", clock=lambda: now[0], lease=5)
        recover = lambda c: read(alias / c.token / "ranks.json")
        assert l.acquire("segment", recover) is None
        now[0] = 6.0
        new, prev = l.acquire("segment", recover)
        assert new.generation == 2 and prev["recovery"] == {"tokens": 100, "ranks": [1, 2]}
        assert not l.decide(old, "completed", product={"obsolete": True})
        assert l.decide(new, "completed", product={"tokens": 200})
        assert Ledger(shared, "third").inspect("segment")[1]["product"] == {"tokens": 200}


def test_heartbeat_uses_elapsed_local_time(shared):
    a = Ledger(shared, "a")
    a.heartbeat()
    a.claim("case", 1)
    t = [0]
    b = Ledger(shared, "b", lease=5, clock=lambda: t[0])
    assert b.acquire("case", lambda c: None) is None
    t[0] = 6
    a.heartbeat()
    assert b.acquire("case", lambda c: None) is None
    t[0] = 12
    assert b.acquire("case", lambda c: None)[0].generation == 2


def test_static_without_link_and_separate_storage(shared, monkeypatch):
    def no_link(*args):
        raise OSError(errno.EOPNOTSUPP, "no hardlinks")

    monkeypatch.setattr(os, "link", no_link)
    models = {f"m{i}": {"legacy_hours": i + 1} for i in range(7)}
    run = shared / "run"
    run.mkdir()
    manifest = {"release": "a" * 64}
    roots = {n: shared / n for n in ("state", "results", "checkpoints")}
    one = configure(run, roots, manifest, models, (1, 2), init=True)
    two = configure(run, roots, manifest, models, (2, 2))
    assert not one & two and one | two == models.keys()
    assert shard_map(models, 2) == shard_map(dict(reversed(list(models.items()))), 2)
    with pytest.raises(ValueError):
        configure(run, roots, manifest, models, (1, 3))
    with pytest.raises(FileNotFoundError):
        configure(run, {**roots, "state": shared / "wrong"}, manifest, models, (1, 2))
    l = Ledger(roots["state"], "sole", static=True)
    c, _ = l.acquire("task", lambda _: None)
    assert l.decide(c, "completed", product={})
    f = shared / "body"
    f.write_bytes(b"frozen")
    h = hashlib.sha256(b"frozen").hexdigest()
    assert preserve(roots["checkpoints"], f, h, static=True).read_bytes() == b"frozen"
    with pytest.raises(ValueError):
        preserve(roots["checkpoints"], f, "b" * 64, static=True)


def test_unrelated_state_and_partial_group(tmp_path):
    p = tmp_path / "claim.json"
    bind(p, {"release": "A"})
    with pytest.raises(ValueError):
        bind(p, {"release": "B"})
    from tide_calibration_node import endpoint

    publish(tmp_path / "plan.json", {"cases": {"dev": {"target": 30, "ranks": 2}}})
    publish(tmp_path / "out/dev/done-0.json", {"tokens": 30})
    assert endpoint(tmp_path, "dev", 30) is None


def test_allocate_within_cpu_ram_and_individual_chips(monkeypatch):
    # This uses synthetic capacity reports and does not enumerate any device.
    monkeypatch.syspath_prepend(str(SCRIPTS.parent / "pilotlab"))
    from r3_efs.node import placement

    gib = 2**30
    chips = {str(i): {"health": "OK", "total": 16 * gib, "used": (8 if i == 0 else 0) * gib} for i in range(4)}
    report = {
        "capacity": {"threads": 16, "memory_limit": 40 * gib, "memory_headroom": 38 * gib},
        "cards": {str(i): {"chips": {str(j): chips[str(j)] for j in (2 * i, 2 * i + 1)}} for i in range(2)},
    }
    task = dict(world=4, threads=2, ram_mib=4096, backend="npu", hbm_mib=8192)
    assert sorted(placement(task, report, [])) == ["0", "0", "1", "1"]
    assert placement({**task, "hbm_mib": 10240}, report, []) is None
    single = {**task, "world": 1, "backend": "cpu"}
    assert placement(single, report, []) == ["cpu"]
    assert placement(task, report, [{"work": task, "boards": ["0", "0", "1", "1"]}]) is None
    assert placement({**task, "threads": 5}, report, []) is None
    assert placement({**task, "ram_mib": 16384}, report, []) is None


def test_group_waits_only_on_capable_instances(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPTS.parent / "pilotlab"))
    from r3_efs.node import next_work

    gib = 2**30
    report = dict(capacity=dict(threads=16, memory_limit=40*gib, memory_headroom=30*gib),
                  cards={str(i): {"chips": {"0": dict(health="OK", total=16*gib, used=0)}} for i in range(4)})
    group = dict(name="group", world=4, threads=1, ram_mib=100, backend="npu", hbm_mib=8192)
    filler = {**group, "name": "filler", "world": 1}
    small = {**report, "cards": {k: v for k, v in report["cards"].items() if k != "3"}}
    active = {"existing": {"work": {**filler, "name": "existing"}, "boards": ["0"]}}
    ledger = Ledger(tmp_path, "one")
    other = Ledger(tmp_path, "two")
    candidates = [group, filler]
    assert next_work(candidates, report, active, ledger, lambda _: None) is None
    assert ledger.inspect("group")[2] is None
    assert next_work(candidates, small, active, ledger, lambda _: None)[0] == filler
    assert next_work(candidates, report, {}, other, lambda _: None)[0] == group
    second = {**filler, "name": "second"}
    assert next_work([group, second], report, active, ledger, lambda _: None)[0] == second
