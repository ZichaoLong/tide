"""Model-free observations and a real chain of runq group checkpoints."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import gzip
import json
from pathlib import Path
import threading
import time
from types import SimpleNamespace

import pytest

from runqlib.shared_io import atomic_json
from runqlib.work_checkpoint_group import CheckpointUsage
from runqlib.work_checkpoint_mail import save
from runqlib.work_history import HistoryCollector, opt_in, verify_successor
from runqlib.work_ledger import Journal, recovery_checkpoint, latest_checkpoint
from scripts.remote_site import r5_storage as disk
from scripts import r5_scheduling, tide_now


def init(root):
    manifest = dict(files={"a":dict(bytes=1024)})
    atomic_json(root/"base/site-release.json", manifest)
    program = root/"programs"/("a"*64)
    atomic_json(program/"site-release.json", manifest)
    (root/"current").symlink_to(program)
    task = dict(id="train", checkpoint_keep=2, restart="checkpoint", allow_yield=True,
                metadata=dict(r4=dict(cohort="A", case=dict(model_id="a", target_tokens=100, update_tokens=10))),
                variants=[dict(id="pair", argv=["true"], backend="cpu", threads=1, ram_mib=1)])
    return Journal(root/"state", dict(schema="runq.workload.v1", id="fixture", rolling=True, tasks=[task]))


def grant(j, owner):
    head = j.claim(j.get("train"), owner, dict(variant="pair", parts=[dict(node=owner, slots=[[0,0],[1,0]])]))
    assert j.start_group(head)
    return j.get("train")


def publish(j, h, step, usage, *, history=False):
    def one(rank):
        return save(Journal.for_rank(j.path,"train"), h, rank, 2, step, pin=False,
                    mode="group", yield_back=False, history=history, writer=lambda f:f.write(bytes([rank])*100))
    with ThreadPoolExecutor(2) as pool:
        a, b = list(pool.map(one, (0,1)))
    assert not usage.observe(b)
    note = usage.observe(a)
    atomic_json(j.attempt(h)/"metrics/io-r0.json", dict(retained=note))
    return note


@contextmanager
def meter(root, j):
    instance = disk.Storage(root, j)
    try:
        yield instance
    finally:
        instance.close()


def tick(m, stamp, retained=None):
    hints = SimpleNamespace(retained=retained or {}, shard_bytes={"a":200})
    m.update(stamp,*disk.snapshot(m.journal, hints))
    return disk.read(m.area/"storage.json")


def test_skipped_generations_preserve_the_only_restore_source(tmp_path, monkeypatch):
    j = init(tmp_path)
    usage = CheckpointUsage()
    start = int(time.time())
    with meter(tmp_path, j) as m:
        h = grant(j, "one")
        for step in (1, 2, 3):
            note = publish(j, h, step, usage)
        for t in (0, 30):
            s = tick(m, start+t, {("train", 1):note})
            assert s["checkpoints"] == 400 and not s["older"]
        cp = recovery_checkpoint(j,h,yielded=False)
        assert j.transition(h,"pending",checkpoint=cp,reason="lost_participant")
        for host in ("two","three"):
            h = grant(j, host)
            assert not recovery_checkpoint(j, h, yielded=False)
            assert j.transition(h,"pending",checkpoint=h["checkpoint"], reason="lost_participant")
        h = grant(j, "four")
        assert h["checkpoint"] == cp
        area = j.attempt(h)
        tmp = area/"checkpoints/4/tmp-hard-kill"
        tmp.parent.mkdir(parents=True)
        tmp.write_bytes(b"unfinished")
        s = tick(m,start+120)
        assert s["history"] == s["checkpoints"] == 400 and not s["older"]
        assert latest_checkpoint(area) is None
        assert latest_checkpoint(area.parent/"1")["step"] == 3
        assert s["attempts"] == 4
    with meter(tmp_path,j) as m:
        for i in range(3):
            s = tick(m, start+450+i*350)
        assert s["residue"] == 10 and s["history"] == 400
        assert s["known"] == 4
        note = publish(j,h,5,usage)
        assert j.transition(h,"pending",checkpoint=recovery_checkpoint(j,h,yielded=False))
        h = grant(j, "five")
        newer = publish(j,h,6,usage)
        s = tick(m,start+1500,{("train",4):note,("train",5):newer})
        assert s["older"] == 400 and s["checkpoints"] == 800 and s["history"] == 600
        assert latest_checkpoint(area.parent/"1")["step"] == 3
        # The cached total survives a permission problem. No metadata failures gate training.
        monkeypatch.setattr(disk, "inspect", lambda *a: (_ for _ in ()).throw(PermissionError()))
        t = tick(m,start+5500,{("train",4):note,("train",5):dict(newer,step=5,bytes=100000)})
        assert t["checkpoints"] == 800 and t["failures"] > 0
        assert publish(j,h,7,usage)["groups"] == 2


def test_reclaim_reports_survive_late_rank_updates_and_restart(tmp_path, capsys):
    j = init(tmp_path)
    usage = CheckpointUsage()
    notes = {}
    for g in (1, 2, 3):
        h = grant(j, f"node-{g}")
        opt_in(j, h)
        for step in (g*2-1, g*2):
            notes["train", g] = publish(j, h, step, usage, history=True)
        if g < 3:
            cp = recovery_checkpoint(j, h, yielded=False)
            assert j.transition(h, "pending", checkpoint=cp, reason="lost_participant")
    verify_successor(j, h, 6)
    flag = j.path / "authority/pause-history"
    hints = SimpleNamespace(retained=notes, shard_bytes={"a":200})
    for run in (0, 1):
        collector = HistoryCollector(j, grace=0)
        m = disk.Storage(tmp_path, j, collector=collector)
        def sample():
            m.next = 0
            hints.retained = notes.copy()
            m.sample(hints)
            m.future.result(timeout=5)
            for future, *_ in collector.active.values():
                future.result(timeout=5)
            return disk.read(m.area / "storage.json")
        try:
            atomic_json(flag, {})
            s = sample()
            assert s["checkpoints"] == (1200 if not run else 600)
            assert s["cleanup"]["paused"] and not s["cleanup"]["active"]
            flag.unlink()
            for _ in range(3):
                s = sample()
            assert s["checkpoints"] == 600 and s["history"] == 200 and not s["older"]
            assert not s["inferred"] and s["reclaimed"] == 600
            assert s["groups"]["A"]["reclaimed"] == 600 and s["known"] == 3
            assert not s["cleanup"]["pending"] and not s["cleanup"]["failures"]
            assert disk.compact(j.path)["reclaimed"] == 600
            disk.display(tmp_path, j.path, detail=True)
            assert "已回收权重" in capsys.readouterr().out
            assert latest_checkpoint(j.attempt(h).parent/"1") is None
            assert latest_checkpoint(j.attempt(h).parent/"2")["step"] == 4
        finally:
            m.close()


def test_storage_direct_reads_and_no_unbounded_scans(tmp_path, monkeypatch, capsys):
    j = init(tmp_path)
    disk.display(tmp_path,j.path,quota=2048)
    assert "等待" in capsys.readouterr().out
    assert disk.reference(tmp_path) == 2048*2**30
    with pytest.raises(ValueError):
        disk.display(tmp_path,j.path,quota=float("nan"))
    start = int(time.time())
    seen = []
    real = disk.os.scandir
    def bounded(path):
        assert Path(path) not in (tmp_path, j.path, j.path/"attempts")
        seen.append(path)
        return real(path)
    with meter(tmp_path,j) as m:
        monkeypatch.setattr(disk.os, "scandir", bounded)
        before = disk.installed(tmp_path,j.path)
        assert before == 2048+2*(tmp_path/"base/site-release.json").stat().st_size+(j.path/"workload.json").stat().st_size
        hints = SimpleNamespace(retained={}, shard_bytes={"a":200})
        tasks, heads, _ = disk.snapshot(j,hints)
        heads["train"] = (2000, "accepted", 4000, 10, 5)
        seen.clear()
        m.update(start, tasks, heads, {})
        assert len(seen) <= 1 + 4*disk.PROBES
        assert sum("read" in r for r in m.rows["train"].values()) == disk.LIMIT
        s = disk.read(m.area/"storage.json")
        assert s["known"] == 0 and s["inferred"] == 600
        assert s["attempts"] == 2000 and len(s["volumes"]) == 1
        atomic_json(m.area/"status.json", dict(at=start,revision=16,seq=3))
        atomic_json(j.path/"coordinator-brief.json", dict(sampled_at=start,counts={},visible_chips=0,
                    idle_chips=0,recent_nodes=0,total=1))
        seen.clear()
        tide_now.summary(j.path)
        disk.display(tmp_path, j.path, detail=True)
        output = capsys.readouterr().out
        assert "磁盘估算" in output and "2000" in output and "大项 train" in output
        assert not seen
        disk.display(tmp_path,j.path,as_json=True)
        assert json.loads(capsys.readouterr().out)["quota"] == 2048*2**30


def test_quota_growth_compact_and_unknown_coverage(tmp_path):
    j = init(tmp_path)
    for n, label in [(69,"观察"),(70,"关注增长"),(85,"检查余量"),(95,"紧急核对配额")]:
        assert disk.level(n,100) == label
    with meter(tmp_path,j) as m:
        series = []
        for i in range(800):
            d6,d24 = disk.trend(series, i*900, i*1024, i*512, i*256)
        assert len(series)==673 and (d6,d24)==(24*1024,96*1024)
        s = disk.report({"private": ("A",300,8)}, {"private": (3,"running",7,1,3)},
                        {},series,800*900,1000,2000)
        s.update(series=series,failures=0)
        atomic_json(m.area/"storage.json",s)
        small = disk.compact(j.path)
        assert "private" not in json.dumps(small) and len(gzip.compress(json.dumps(small).encode())) < 5000
        tables = r5_scheduling.scheduling_tables(dict(members={},scheduling=dict(storage=small)))
        assert tables["storage"][0]["inferred"]==300
        assert tables["storage_groups"][0]["cohort"]=="A" and len(tables["storage_trend"])==169
        atomic_json(m.area/"storage.json",{"wrong":"format"})
        assert not disk.compact(j.path)


def test_one_background_round_at_most(tmp_path, monkeypatch):
    j = init(tmp_path)
    stalled, release = threading.Event(), threading.Event()
    calls = []
    def slow(*args):
        calls.append(1)
        stalled.set()
        release.wait(5)
    hints = SimpleNamespace(retained={}, shard_bytes={})
    with meter(tmp_path,j) as m:
        monkeypatch.setattr(m,"update",slow)
        m.sample(hints)
        assert stalled.wait(2)
        m.next = 0
        m.sample(hints)
        assert calls == [1]
        release.set()
    assert calls == [1]


def test_storage_separate_volumes_and_dangling_alias(tmp_path, monkeypatch):
    state = tmp_path / "state"
    state.mkdir()
    (state / "attempts").symlink_to(tmp_path / "missing")
    v = disk.volumes(tmp_path, state)
    assert len(v) == 2 and v[1]["free"] is None
    original = Path.stat
    (tmp_path / "missing").mkdir()
    def separate(folder, **kw):
        info = original(folder, **kw)
        return SimpleNamespace(st_dev=info.st_dev+1) if folder == state/"attempts" else info
    monkeypatch.setattr(Path,"stat",separate)
    v = disk.volumes(tmp_path, state)
    assert len(v)==2 and v[0]["names"]==["程序","状态"] and v[1]["free"]>0
