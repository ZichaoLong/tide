"""One actual task definition. Reported aggregate counts, hypothetical tenants."""
from pathlib import Path
import time

import pytest

from scripts import tide_now
from scripts.remote_site import r4_dispatch, research_groups, trial_bridge
from scripts.remote_site.r5_telemetry import Monitor, display_trials
from scripts.r5_scheduling import scheduling_tables
from test_r5_trials import field_fleet


def site(tmp_path, monkeypatch, layout, *, old=False, evaluate=True):
    from runqlib.work_policy import critical_path
    from runqlib.work_trial import signature
    j, m, placement, grants, keys = field_fleet(tmp_path, monkeypatch, current=True)
    k = keys[1]
    # The other three paths are out of scope. Preserve all occupied chips.
    for name in keys[2:]:
        j.config["tasks"][name]["scale"] = dict(j.config["tasks"][name]["scale"], migrate=False)
    m.policy.length = critical_path(j.config["tasks"], j.cache, m.policy.hints)
    m.advanced = m.prepare_enabled = True
    task = j.config["tasks"][k]
    v = next(v for v in task["variants"] if v["chips"] == 4)
    for i,free in enumerate(layout + [0]*(23-len(layout)), 11):
        n = m.policy.reports[str(i)]
        n["trial_entry"] = r4_dispatch.trial_entry()
        for c in n["chips"]:
            c["peers"] = int(c["physical"] < 8-free)
        if free == 8:
            placement[str(i)] = []
            n["group_seen"].clear()
            grants[str(i)]["tasks"] = []
        else:
            group = []
            for slot in range(8-free):
                name = f"occupied-{i}-{slot}"
                part = dict(labels=n["labels"],slots=[[slot,slot]],node=str(i))
                row = dict(task=name,owner=str(i),parts=[part],generation=5,state="running")
                group.append((row,0,part))
            placement[str(i)] = group
            grants[str(i)]["tasks"] = [s["task"] for s,_,_ in group]
            n["group_seen"] = {name:5 for name in grants[str(i)]["tasks"]}
    sample = m.policy.reports["11"]
    if old:
        from runqlib.work_aux import shape
        for n in list(m.policy.reports.values())[11:]:
            n.update(bridge_entry=n.pop("trial_entry"), bridge_identity="r27", verified_predecessors=("r26",),
                     bridge_shapes=[shape(w)["id"] for w in task["variants"]])
        sample = dict(sample, bridge_identity="r26")
    m.resize.trials[signature(task,v,sample)] = dict(task=k,at=m.policy.now-240, generation=5, after=4,
        chip="910B1", reason="ok",ratio=.96, seconds=m.policy.hints[k]["cross_source_s"]/1.20,
        variant=v["id"],route="bridge" if old else "native")
    if evaluate:
        m.resize.advance(m,j.cache,m.policy.reports,placement)
    return j,m,k,placement


@pytest.mark.parametrize("layout", [[6,6,4,4],[6,6,2,2,2,2],[6,6]+[1]*8,[6,6,4,2,1,1]])
def test_slow_four_no_group(tmp_path,monkeypatch,layout,capsys):
    j,m,k,_ = site(tmp_path,monkeypatch,layout,old=True)
    assert not m.resize.active
    assert m.resize.reviews[k]["reason"] == "gain"
    monkeypatch.setattr(time,"time",lambda:m.policy.now)
    Monitor(j).sample(m)
    research_groups.show_long(tmp_path,False,["1058"])
    text = capsys.readouterr().out
    assert "空 20/184" in text
    assert "实测1.20倍 折后0.96倍 预计提速不足，8卡等完整空组" in text
    assert "显存或占用受限" not in text


def test_slow_four_uses_available_eight(tmp_path,monkeypatch,capsys):
    j,m,k,_ = site(tmp_path,monkeypatch,[8,6,6])
    r = m.resize.active[k]
    assert (r["phase"],r["after"]) == ("trial",8)
    d = r["assessment"]
    assert d["basis"] == "narrow" and d["scaled"] == pytest.approx(1.84,.01)
    assert 1.65 < d["predicted"] < 1.70
    assert not list(tmp_path.rglob("yield.json"))
    display_trials(dict(evaluation=m.resize.reviews[k]["widths"]))
    text = capsys.readouterr().out
    assert "比例修正" in text and "1.20" in text and "1.68" in text and "待试跑" in text


def test_legacy_proof_tied_to_frozen_runtime():
    identity = dict(batch="tide-r5-b5f3c2163a99",revision=27,
                    implementation="e022c5db4c18893917e1d1bcdbe8fc4ca0847a6b119ce6b8fa710ccbd2405bf9",
                    application_sha256="66a0c0ca8b8354883eee59dd4830f63944c5a11a43ddc81ce8de48d4b341383d")
    entry = r4_dispatch.trial_entry()
    assert len(trial_bridge.verified_predecessors(identity,entry)) == 1
    assert not trial_bridge.verified_predecessors(identity,"other")
    for field in identity:
        assert not trial_bridge.verified_predecessors(dict(identity,**{field:"other"}),entry)


def test_control_status_readonly(tmp_path,monkeypatch,capsys):
    import json
    from test_r4_train import ROOT
    monkeypatch.syspath_prepend(str(ROOT/"scripts/remote_site"))
    from entry import resize_status
    resize_status(tmp_path,True)
    result = json.loads(capsys.readouterr().out)
    assert all(result["settings"].values()) and result["age_s"] is None
    assert not list(tmp_path.iterdir())
    (tmp_path/"authority").mkdir()
    (tmp_path/"authority/pause-prepare").touch()
    resize_status(tmp_path,True)
    assert json.loads(capsys.readouterr().out)["settings"]==dict(enabled=True,advanced=True,prepare=False)


def test_history_and_cost():
    history = [dict(g=3,first_step=1,step=11,compute=22,ended=40,state="pending"),
               dict(g=4,first_step=11,step=15,compute=5,started=45,via="resize",restore=10)]
    members = dict(a=dict(group="E",stage="train",generation=4,state="running",case=dict(model_id="a"),
                          schedule=history))
    stats = dict(actions=[dict(task="a",generation=3,action="move",outcome="progress",mode="direct",
                        assessment=dict(net_s=1000,ratio=1.6,remaining_s=6000), elapsed_s=10)],
                 evaluations={"a":[4,50,[dict(width=8,reason="no_group")]]})
    result = scheduling_tables(dict(members=members,scheduling=stats,sampled_at=60))
    a = result["resize_actions"][0]
    assert (a["compute_speedup"], a["observed_redo_steps"], a["until_next_start_s"]) == (2,1,5)
    assert a["net_s"] == 1000
    assert result["resize_evaluations"][0]["reason"] == "no_group"
