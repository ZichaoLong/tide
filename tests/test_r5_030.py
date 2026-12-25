"""Scheduling-only changes for the unchanged R5 research plan."""
import json
import time
from types import SimpleNamespace
import pytest

from scripts.remote_site import r4_dispatch, r5_controls, trial_bridge
from scripts.remote_site.r5_telemetry import Monitor
from scripts.remote_site.task_codes import short_code
from scripts.r5_scheduling import scheduling_tables
from test_r5_026 import prepare


@pytest.mark.parametrize("version,executor", [
    ("28","3673c56c12fee96b94cae1dee650a7a5dfc3b1cd"),
    ("29","bbd19a93506fe106079b9ee4e457927565c77b1a"),
    ("30","new"), ("31","fixed")])
def test_extra_widening_requires_an_explicit_native_receiver(tmp_path, monkeypatch, version, executor):
    from runqlib.work_trial import receiver
    j, m, grants, keys, tick = prepare(tmp_path, monkeypatch)
    k = keys[1]
    t = j.config["tasks"][k]
    t["scale"] = dict(t["scale"],migrate=False)
    assert r4_dispatch.expandable(t)
    j.cache[k]["started_at"] = m.policy.now-180
    m.policy.hints[k].update(widen=True,measure_first=True)
    m.advanced = m.policy.adaptive = True
    m.policy.j = j
    m.policy.setting = {"mode":"auto"}
    m.policy.stable = {}
    m.policy.adjustments = {k:dict(action="widen", width=8, id="operator", generation=5,
                                   expires=m.policy.now+1800)}
    for node in m.policy.reports.values():
        node["labels"].update(program=version,executor=executor,chip_model="910B2")
        node.update(native_trials=True, trial_entry=r4_dispatch.trial_entry(), adaptive_trials=int(version)>=30)
    # Keep unrelated paths from occupying the single trial slot during warmup.
    for name in keys[2:]:
        j.cache[name]["started_at"] = m.policy.now
    tick()
    if int(version) < 30:
        tick()
        assert not m.resize.active
        assert m.resize.reviews[k]["reason"] == "adaptive_worker"
        assert not any(m.bridge.key in grant["tasks"] for grant in grants.values())
        assert all(not trial_bridge.compatible(n["labels"], dict(implementation="r5"))
                   for n in m.policy.reports.values())
        # A newly allocated instance can still measure this old source.
        target = next(n for n in m.policy.reports.values() if len(n["chips"]) == 8 and not n["group_seen"])
        target.update(adaptive_trials=True)
        target["labels"].update(program="31",executor="fixed")
        tick()
    rec = m.resize.active[k]
    assert rec["phase"] == "trial" and rec["after"] == 8 and not rec["cross"]
    assert not rec.get("aux") and grants[rec["target"]]["trial"]["adaptive"]
    assert k not in grants[rec["target"]]["tasks"]
    assert k in grants[rec["source"]]["tasks"]
    assert receiver(t, m.policy.reports[rec["target"]])["trial_entry"] == r4_dispatch.trial_entry()
    assert not list(tmp_path.rglob("yield.json"))


def test_resources_counts_only_confirmed_extended_receivers(tmp_path, monkeypatch, capsys):
    from scripts.remote_site.panel_table import hardware_rows
    from scripts.remote_site.research_groups import arrangement
    j, m, _, _, _ = prepare(tmp_path, monkeypatch)
    nodes = list(m.policy.reports.values())
    for node in nodes:
        node.update(native_trials=True, trial_entry=r4_dispatch.trial_entry())
    nodes[-1].update(adaptive_trials=True, drain=True)
    nodes[-2].update(adaptive_trials=True)
    nodes[-3].update(adaptive_trials=True, trial_entry="other")
    Monitor(j).sample(m)
    hw = json.loads((tmp_path/"authority/research-progress.json").read_bytes())["hardware"]
    one = next(h for h in hw if h["chip"] == "910B1")
    assert one["trial_hosts"] == 22 and one["adaptive_hosts"] == 2 and one["adaptive_max"] == 6
    assert "扩展试跑 2 最大空组 6" in next(hardware_rows([one]))[-1]
    r5_controls.dispatch_view(tmp_path, SimpleNamespace(action="resources", args=[], json=False))
    assert "910B1 2/23 台，最大空组 6" in capsys.readouterr().out
    assert "030及以上" in arrangement(dict(reason="adaptive_worker"))


def test_startup_identifies_older_failed_join_without_reading_all_logs(tmp_path, monkeypatch, capsys):
    import sys
    from pathlib import Path
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/"scripts/remote_site"))
    import entry
    session = "c"*32
    failure = dict(reason="JOIN rc=2 session="+session, session=session, at=1, revision=29)
    path = tmp_path/"startup"/(session+".join.log")
    assert entry.join_diagnosis(tmp_path, failure) == failure
    path.parent.mkdir()
    event = dict(schema="runq.v1", error="unknown logical task: runq-restore-check-v1-e144b6f291")
    path.write_text("x"*10000+"\n"+json.dumps(event)+"\n")
    diagnosed = entry.join_diagnosis(tmp_path, failure)
    assert diagnosed["join_failure"] == "auxiliary_task_mismatch"
    entry.printed(SimpleNamespace(action="startup", json=False), diagnosed)
    text = capsys.readouterr().out
    assert "最近失败" in text and "rev=29" in text and "扩卡试跑" in text and "031" in text
    with path.open("a") as out:
        print(json.dumps(dict(event, error="unknown logical task: normal")), file=out)
    assert entry.join_diagnosis(tmp_path, failure) == failure
    invalid = dict(failure, session="../bad")
    assert entry.join_diagnosis(tmp_path, invalid) == invalid


def test_board_reads_only_snapshot(tmp_path, monkeypatch, capsys):
    j,m,_,keys,tick = prepare(tmp_path,monkeypatch)
    k, child = keys[:2]
    j.config["tasks"][child].update(after=[k])
    j.cache[child].update(state="pending")
    j.config["tasks"][k]["after"] = []
    m.policy.supply = dict(at=m.policy.now, losses=0, pressure=False, setting="auto", delay=3, complete=True,
                           ready=0,matched=0,ms=1,classes={"B1":dict(usable=12,total=32,idle=15,matched=0,
                              spare=12,largest=8,groups={"8":1,"4":1},mode="abundant")})
    Monitor(j).sample(m)
    path=tmp_path/"authority/research-progress.json"
    before=path.read_bytes()
    def read(action,*args):
        r5_controls.dispatch_view(tmp_path,SimpleNamespace(action=action,args=args,json=False,group=None))
        return capsys.readouterr().out
    assert "充裕" in read("resources")
    text=read("deps",short_code(child))
    assert "直接前置" in text and short_code(k) in text and "40.0%" in text
    assert "等依赖" in read("waiting")
    assert path.read_bytes()==before
    fleet=json.loads((tmp_path/"authority/fleet.json").read_bytes())
    supply=scheduling_tables({"scheduling":dict(supply=fleet["supply"]), "members":{}})["supply"]
    assert supply[0]["usable"]==12 and supply[0]["mode"]=="abundant"


def test_long_stability_needs_two_complete_saves_and_expires(tmp_path,monkeypatch):
    from concurrent.futures import Future
    j,m,_,keys,_ = prepare(tmp_path,monkeypatch)
    k,q = keys[:2]
    # Two pilots in exactly the same capacity scope.
    t=j.config["tasks"][k]
    j.config["tasks"][q]["capacity"]=t["capacity"]
    j.cache[q]["variant"] = j.cache[k]["variant"]
    j.cache[q]["parts"] = j.cache[k]["parts"]
    pilots=r4_dispatch.Pilots(j,"app")
    def sample(saved,now,age=2000):
        evidence=Future()
        proof=dict(initial=saved,variant=j.cache[k]["variant"],runtime=age,saved=saved,first=1,
                   step=saved+1,peak_mib=123,until=now+120)
        evidence.set_result((proof,dict(reason="符合",at=now)))
        pilots.pending[(k,5)]=evidence
        pilots.last={(x,5):now for x in keys}
        output={x:dict(generation=5) for x in keys}
        pilots.sample(j.config["tasks"], j.cache,output,now)
        return output[k]
    now=time.time()
    try:
        assert "mature_until" not in sample(24,now)
        assert "mature_until" not in sample(24,now+45)
        assert "mature_until" not in sample(25,now+90,age=1799)
        assert sample(26,now+135)["mature_until"] == now+255
        assert "mature_until" not in sample(27,now+300)
    finally:
        pilots.pool.shutdown()


def test_speedup_cost_and_error_fields():
    packet=dict(members={"x":dict(case=dict(model_id="x"),generation=2,state="running",stage="long",group="J",
            schedule=[dict(g=1,first_step=1,step=5,compute=10),dict(g=2,first_step=6,step=10,compute=5,via="resize")])},
            scheduling=dict(actions=[dict(task="x",generation=1,action="move",outcome="progress",
                assessment=dict(prior=1,raw=2.2,ratio=1.8))]))
    action=scheduling_tables(packet)["resize_actions"][0]
    assert action["compute_speedup"]==2
    assert [action[k+"_relative_error"] for k in ("prior","raw","ratio")]==[-.5,.1,-.1]


def test_waiting_cohort_all_stages_default_priority_and_slicing(tmp_path, capsys):
    from runqlib.shared_io import atomic_json
    tasks = {f"member-{i}":dict(metadata=dict(r4=dict(
        stage=("probe","restore","exploration24","long96")[i%4], cohort="J",
        case=dict(model_id="example"), family="test"))) for i in range(24)}
    j = SimpleNamespace(cache={}, config=dict(tasks=tasks), control=SimpleNamespace(controls={}))
    manager = SimpleNamespace(policy=SimpleNamespace(hints={}), resize=SimpleNamespace(j=j))
    rows = r5_controls.queue_board(manager, {"follow":[dict(stage="long96")]}, {}, time.time())
    assert all(r["priority"]==0 and "J" in r["groups"] for r in rows.values())
    atomic_json(tmp_path/"authority/research-progress.json",dict(at=time.time(),queue=rows))
    args = SimpleNamespace(action="waiting",args=[],json=True,group="J")
    def count():
        r5_controls.dispatch_view(tmp_path,args)
        result = json.loads(capsys.readouterr().out)
        return result["total"], len(result["tasks"])
    assert count()==(24,24)
    args.group="follow"
    assert count()==(6,6)
    args.start=3
    args.limit=2
    assert count()==(6,2)
