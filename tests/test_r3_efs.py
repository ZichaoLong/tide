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


def test_unreadable_lost_task_only_blocks_that_task(shared):
    a = Ledger(shared, "a")
    a.heartbeat()
    a.claim("broken", 1)
    a.claim("healthy", 1)
    now = [0]
    b = Ledger(shared, "b", lease=5, clock=lambda: now[0])
    def recover(claim):
        if claim.task == "broken":
            raise ValueError("foreign attempt identity")
        return {"tokens": 7}
    assert b.acquire("broken", recover) is None
    now[0] = 6
    assert b.acquire("broken", recover) is None
    assert b.inspect("broken")[1]["status"] == "blocked"
    assert "foreign attempt identity" in b.inspect("broken")[1]["reason"]
    _, previous = b.acquire("healthy", recover)
    assert previous["recovery"] == {"tokens": 7}


def test_static_without_link_and_separate_storage(shared, monkeypatch):
    def no_link(*args):
        raise OSError(errno.EOPNOTSUPP, "no hardlinks")

    monkeypatch.setattr(os, "link", no_link)
    models = {f"m{i}": {"legacy_hours": i + 1} for i in range(7)}
    run = shared / "run"
    run.mkdir()
    manifest = {"release": "a" * 64}
    roots = {n: shared / n for n in ("state", "results", "checkpoints")}
    with pytest.raises(ValueError, match="1/N"):
        configure(run, roots, manifest, models, (2, 2))
    one = configure(run, roots, manifest, models, (1, 2))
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


def test_blocked_retry_retains_owners_and_recovery(shared):
    a, b = Ledger(shared, "a"), Ledger(shared, "b")
    first = a.claim("training", 1)
    assert a.decide(first, "blocked", failures=2, reason="unavailable", recovery={"tokens": 16})
    assert b.inspect("training")[1]["status"] == "blocked"
    old = (a.files("training", 1) / "decision.json").read_bytes()
    assert a.retry_blocked("training", 1) == b.retry_blocked("training", 1)
    second, previous = b.acquire("training", lambda _: None)
    assert second.generation == 2 and previous["recovery"] == {"tokens": 16} and previous["failures"] == 0
    assert b.decide(second, "completed", product={})
    assert (a.files("training", 1) / "decision.json").read_bytes() == old
    assert a.inspect("training")[1]["status"] == "completed"
    with pytest.raises(ValueError):
        a.retry_blocked("training", 2)


@pytest.mark.parametrize("links", [True, False])
def test_shared_client_probe(shared, monkeypatch, links):
    from concurrent.futures import ThreadPoolExecutor
    from r3_efs.share import probe
    if not links:
        def unsupported(*_):
            raise OSError(errno.EOPNOTSUPP, "no hardlinks")
        monkeypatch.setattr(os, "link", unsupported)
    paths = {k:shared / k for k in ("state", "checkpoints", "results")}
    with ThreadPoolExecutor(2) as pool:
        results = list(pool.map(lambda i: probe(paths, "test", (i, 2), 8), (1, 2)))
    assert results[0] == results[1]
    assert results[0]["result"] == ("dynamic_claims_supported" if links else "fixed_shards_only")
    assert not (paths["state"] / "tasks").exists()


def test_single_preparation_error_does_not_stop_healthy_worker(tmp_path, monkeypatch):
    from types import SimpleNamespace
    monkeypatch.syspath_prepend(str(SCRIPTS.parent / "pilotlab"))
    from r3_efs import node
    ledger = Ledger(tmp_path / "state", "instance")
    tasks = [dict(name=name, world=1, backend="npu", hbm_mib=1, ram_mib=1, threads=1,
                  order=0, kind="segment") for name in ("healthy", "broken")]
    cap = dict(capacity=dict(threads=4, memory_limit=2**30, memory_headroom=2**30),
               cards={str(i):dict(chips={"0":dict(health="OK", total=2**30, used=0)}) for i in range(2)})
    def done():
        return all((rec := ledger.inspect(w["name"])[1]) and rec["status"] in ("completed", "blocked") for w in tasks)
    study = SimpleNamespace(ledger=ledger, release=tmp_path, results=tmp_path / "results", names={}, blocked={},
                            data={"deadline":None, "source_deadline_unix":1}, ready=lambda _:tasks, finish=done)
    class Engine:
        def __init__(self, *_, allocation):
            assert allocation["image"] == node.migration.EFS_IMAGE
        def recovery(self, c): return None
        def commands(self, w, *_):
            if w["name"] == "broken":
                raise ValueError("unreadable task input")
            return [["true"]]
        def product(self, *_): return {"accepted":True}
        def folder(self, c): return tmp_path / c.token
    class Queue:
        def __init__(self, *_): pass
        def report(self): return cap
        def submit(self, w, c, cmds, boards, *_): return dict(work=w, claim=c, keys=["good"], boards=boards, port=4000)
        def states(self, x):
            rec = ledger.inspect("broken")[1]
            return ["completed" if rec and rec["status"] == "blocked" else "running"]
        def close(self): pass
    monkeypatch.setattr(node, "observed_runtime", lambda:node.migration.TARGET)
    monkeypatch.setattr(node, "Queue", Queue)
    monkeypatch.setattr(node, "Execution", Engine)
    monkeypatch.setenv("TIDE_EFS_STATIC", "0")
    args = SimpleNamespace(site="test", task=None, idle_exit=1, resume_from=None)
    node.serve(args, study, tmp_path, tmp_path, {"release":"e"*64}, None)
    assert ledger.inspect("healthy")[:2] == (1, read(ledger.files("healthy", 1) / "decision.json"))
    assert ledger.inspect("healthy")[1]["status"] == "completed"
    assert ledger.inspect("broken")[1]["failures"] == 2
    assert read(study.results / "sessions/instance/status.json")["reason"] == "final"


def test_one_session_drains_after_its_own_work(tmp_path, monkeypatch):
    from types import SimpleNamespace
    monkeypatch.syspath_prepend(str(SCRIPTS.parent / "pilotlab"))
    from r3_efs import node
    ledger = Ledger(tmp_path / "state", "first")
    results = tmp_path / "results"
    cap = dict(capacity=dict(threads=4, memory_limit=2**30, memory_headroom=2**30),
               cards={str(i):dict(chips={"0":dict(health="OK", total=2**30, used=0)}) for i in range(2)})
    work = [dict(name=n, world=1, backend="npu", hbm_mib=1, ram_mib=1, threads=1, order=0, kind="segment")
            for n in ("running", "later")]
    study = SimpleNamespace(ledger=ledger, release=tmp_path, results=results, ready=lambda _:work, finish=lambda:False)
    class Engine:
        def __init__(self, *_, allocation):
            assert allocation["image"] == node.migration.EFS_IMAGE
        def recovery(self, *_): return None
        def commands(self, *_): return [["true"]]
        def product(self, *_): return {"accepted":True}
        def folder(self, c): return tmp_path / c.token
    class Queue:
        def __init__(self, *_): self.checks = 0
        def report(self):
            assert self.checks < 5
            return cap
        def submit(self, w, c, cmds, boards, *_):
            assert w["name"] == "running"
            return dict(work=w, claim=c, keys=["r0"], boards=boards, port=4000)
        def states(self, x):
            self.checks += 1
            if self.checks == 1:
                bind(results / "sessions/first/drain.json", {"session":"first"})
                return ["running"]
            return ["completed"]
        def close(self): pass
    monkeypatch.setattr(node, "observed_runtime", lambda:node.migration.TARGET)
    monkeypatch.setattr(node, "Queue", Queue)
    monkeypatch.setattr(node, "Execution", Engine)
    monkeypatch.setenv("TIDE_EFS_STATIC", "0")
    node.serve(SimpleNamespace(site="test", task=None, idle_exit=0, resume_from=None), study,
               tmp_path, tmp_path, {"release":"e"*64}, None)
    assert ledger.inspect("running")[1]["status"] == "completed" and not ledger.inspect("later")[2]
    assert not (ledger.state / "drain").exists()
    assert read(results / "sessions/first/status.json")["reason"] == "session_drained"


def test_efs_rank_and_confirmation_get_open_execution_deadlines(tmp_path, monkeypatch):
    import math
    monkeypatch.syspath_prepend(str(SCRIPTS.parent / "pilotlab"))
    import tide_segmented_worker
    import tide_calibration_products
    import tide_efs
    from r3_efs.execution import run_rank
    bind(tmp_path / "plan.json", {"deadline": 1, "cases":{"s0":{"ranks":1}}})
    monkeypatch.setenv("RUNQ_DEVICE", "npu:0")
    monkeypatch.setenv("RUNQ_PHYSICAL_CHIP", "0")
    monkeypatch.setenv("MAFLOW_RUN", "cpu-test")
    monkeypatch.setattr(sys, "argv", ["job.py"])
    bounds = []
    monkeypatch.setattr(tide_segmented_worker, "main", lambda *, deadline:bounds.append(deadline))
    run_rank(tmp_path, "digest", "s0", 0, 1, 1024)
    monkeypatch.setattr(sys, "argv", ["job.py", "_held", str(tmp_path), "seal", "model", "queue-key"])
    monkeypatch.setattr(tide_calibration_products, "run_confirmation", lambda *_, deadline:bounds.append(deadline))
    tide_efs.main()
    assert bounds == [math.inf, math.inf]
    assert read(tmp_path / "plan.json")["deadline"] == 1


def test_shared_strategy_edits_preserve_current_work_and_each_published_policy(shared):
    from r3_efs.study import Study
    from tide_calibration_plan import digest

    def client(name):
        study = Study.__new__(Study)
        study.directory = shared
        study.ledger = Ledger(shared, name)
        study.data = {}
        study.models = {"long": {}, "short": {}}
        return study

    first, second = client("first"), client("second")
    default = first.strategy()
    claim = first.ledger.claim("in-flight", 1)
    preferred = first.set_strategy("first-results", False, ["short", "short"])
    assert second.strategy() == {"mode": "first-results", "fillers": False, "prefer_models": ["short"]}
    with pytest.raises(ValueError, match="模型不在本批"):
        second.set_strategy("finish", True, ["unknown"])
    assert first.strategy() == preferred
    assert second.set_strategy("finish", True, []) == first.strategy() == default
    for policy in (preferred, default):
        assert read(shared / "strategies" / (digest(policy) + ".json")) == policy
    assert first.ledger.decide(claim, "completed", product={"original_owner": "first"})
