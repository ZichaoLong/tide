"""028-compatible scheduling controls. Synthetic inventory, no NPU access."""
from copy import deepcopy
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import pytest

from scripts.remote_site import r5_controls, research_groups
from scripts.remote_site.r5_telemetry import Monitor
from scripts.remote_site.task_codes import short_code
from test_r5_027 import site

ROOT = Path(__file__).resolve().parents[1]


def test_long_text_filters_and_parser(tmp_path, monkeypatch, capsys):
    from runqlib.shared_io import atomic_json
    monkeypatch.syspath_prepend(str(ROOT/"scripts/remote_site"))
    import entry
    rows = {f"long-example-training-task-number-{i}": dict(
        state="running" if i%2 else "pending", generation=i, current=(4 if i%2 else 0),
        prefer=8 if i < 30 else 4, remaining_s=3600*(44-i), reason="capacity_trial_in_progress",
        basis="live", model="model", priority=41, sample_at=None,
        rejections={"gain": 4}, stage="long96") for i in range(40)}
    path = tmp_path/"state/authority/research-progress.json"
    codes = list(map(short_code,rows))
    atomic_json(path, dict(at=time.time(), long=rows, idle={}))
    before = path.read_bytes()
    def call(*args, action="long"):
        monkeypatch.setattr(sys,"argv",["job.py","--root",str(tmp_path),action,*args])
        entry.main()
        return capsys.readouterr().out
    def results(*args):
        text = call(*args)
        assert not text.startswith("{")
        return [c for c in codes if c in text]
    monkeypatch.setattr(entry,"HERE",tmp_path)
    atomic_json(tmp_path/"identity.json",dict(batch="tide-r5-help-test"))
    assert "long --all" in call(action="help")
    for action in ("long", "pilots", "resize"):
        assert "pilots add" in call("--help",action=action)
    assert "--previous" in call("--help",action="export")
    assert results() == codes[:20]
    assert results("--all") == codes
    assert results("--limit", "39") == codes[:39]
    assert results("--start", "21", "--limit", "6") == codes[20:26]
    assert results("--page", "1") == codes[20:]
    assert results("--running","--eight") == codes[1:30:2]
    assert results("--eight") == codes[:30]
    assert results(codes[27],codes[38]) == [codes[27],codes[38]]
    assert "预计提速不足×4" in call(codes[6],"--detail")
    assert len(json.loads(call("--json"))["long"]) == 40
    with pytest.raises(ValueError):
        call("--limit", "0")
    assert path.read_bytes() == before


def test_collision_and_duplicate_rejected():
    with pytest.raises(ValueError,match="不唯一"):
        r5_controls.resolve(["t-1234aaaa","t-1234bbbb"],["1234"])
    with pytest.raises(ValueError,match="不同任务"):
        r5_controls.resolve(["t-1234aaaa"],["1234", "1234aaaa"])


def test_directed_trial_uses_only_eight_and_keeps_source(tmp_path,monkeypatch,capsys):
    j,m,k,placement = site(tmp_path,monkeypatch,[8,4,4],evaluate=False)
    m.resize.last[k] = [m.policy.now-1800, 1, "progress"]
    m.resize.recent[k] = [m.policy.now-1800]
    m.policy.adjustments = {k:dict(action="widen", id="request", generation=5, width=8, expires=time.time()+1800)}
    m.resize.advance(m,j.cache,m.policy.reports,placement)
    rec = m.resize.active[k]
    assert rec["phase"] == "trial" and rec["request"] == "request" and rec["after"] == 8
    Monitor(j).sample(m)
    research_groups.show_long(tmp_path,False,["1058"])
    text = capsys.readouterr().out
    assert "指定8卡" in text and "试跑" in text
    m.policy.adjustments.clear()
    m.policy.now += 16
    m.resize.advance(m,j.cache,m.policy.reports,placement)
    assert not m.resize.active
    assert not list(tmp_path.rglob("yield.json"))


def test_pilot_report_and_stability(tmp_path,monkeypatch,capsys):
    j,m,k,placement = site(tmp_path,monkeypatch,[8,4,4],evaluate=False)
    task = j.config["tasks"][k]
    other, waiting = k+"-peer", k+"-wait"
    for extra in (other,waiting):
        j.config["tasks"][extra] = dict(task, id=extra)
    j.cache[other] = dict(deepcopy(j.cache[k]), task=other)
    v = next(v for v in task["variants"] if v["chips"] == 8)
    j.cache[other]["variant"] = v["id"]
    m.policy.ready.add(waiting)
    m.policy.provider.pilots = SimpleNamespace(details={
        (other,5):dict(peak_mib=48000,reason="符合"), (k,5):dict(reason="等本代保存6步")})
    m.policy.stable = {other:5}
    monitor = Monitor(j)
    monitor.sample(m)
    r5_controls.display_pilots(tmp_path,[short_code(waiting)],False)
    text = capsys.readouterr().out
    assert "稳定证据 1/2" in text and "46.88GiB" in text and "等本代保存6步" in text
    assert all(short_code(t) in text for t in (other,k,waiting))
    m.policy.stable[k] = 5
    assert r5_controls.pilot_board(m,time.time())[0]["reason"] == "可申请已验证方案加1"
    j.cache[other].update(state="accepted")
    assert not r5_controls.pilot_board(m,time.time())


def test_named_controls_read_current_journal(tmp_path,monkeypatch,capsys):
    from runqlib.work_authority import authority_files, singleton
    from runqlib.work_ledger import Journal
    from runqlib.work_adjust import current
    from runqlib.shared_io import atomic_json
    from test_r5_groups import TASKS
    monkeypatch.setenv("RUNQ_AUTHORITY_HOME", str(tmp_path/"seat"))
    k = next(k for k in TASKS if short_code(k).startswith("t-9919"))
    other = k+"-test"
    tasks = [dict(TASKS[k], id=key, after=[]) for key in (k,other)]
    j = Journal(tmp_path/"state", dict(schema="runq.workload.v1", id="lab", rolling=True, tasks=tasks))
    code = short_code(other)
    with singleton(j.path):
        lock = authority_files(j.path)
        t = j.config["tasks"][k]
        v = next(v for v in t["variants"] if v["chips"]==4)
        head = j.transition(j.get(k),"running",generation=5,variant=v["id"])
        snap = j.path/"authority/research-progress.json"
        atomic_json(snap,dict(long={k:dict(generation=4)}))
        with pytest.raises(ValueError,match="换代"):
            r5_controls.adjust(j.path,"resize","8",["9919"],60)
        atomic_json(snap,dict(long={k:dict(generation=5)}))
        with pytest.raises(ValueError,match="已开工"):
            r5_controls.adjust(j.path,"resize","8",["9919",code],60)
        assert not current(lock,j.identity,j.cache,time.time())
        r5_controls.adjust(j.path,"resize","8",["9919"],60)
        r5_controls.adjust(j.path,"pilots","add",[code],10)
        before = current(lock,j.identity,j.cache,time.time())
        assert before[k]["width"]==8 and before[other]["action"]=="extra"
        assert before[k]["expires"] - before[k]["created"] == 3600
        r5_controls.display_requests(before,{})
        assert "扩至8卡" in capsys.readouterr().out
        r5_controls.adjust(j.path,"resize","cancel",["9919"],10)
        assert set(current(lock,j.identity,j.cache,time.time()))=={other}
        assert j.get(k)==head and not list(j.path.rglob("yield.json"))
