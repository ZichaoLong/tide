"""Portable receipts and research evidence from real journal transitions."""
from copy import deepcopy
import json
from pathlib import Path
import sys
import pytest

from scripts import r5_report, r5_return, r5_scheduling, r5_policy
from scripts.remote_site import r5_groups as groups, r5_telemetry as telemetry
from test_r5_groups import PLAN, TASKS, site


def point(c, g=1):
    return dict(at=12*2**20, step=12*2**20//c["update_tokens"], coverage="same",
                nll=2., nll_sum=32768, tokens=16384, split="selection", world=4,
                generation=g, variant="w4")


def test_fixed_panels_and_live_set():
    packet = site()
    members = packet["members"]
    cases = [m["case"] for m in members.values()]
    packet["worksets"] = sets = groups.with_sampling({}, cases, groups.panel_models(PLAN["design"]),
                                                   list(members)[:2])
    ids = {k:groups.members_for(packet,k) for k in sets}
    assert {k:len(v) for k,v in ids.items()} == dict(baseline=48, mechanism=32, mix=24,
                                                      batch=32, **{"mix-first":12, "long":2})
    assert ids["mix-first"] < ids["mix"] < ids["batch"]
    assert set(r5_policy.step_for(PLAN, packet, "priority", {"cohort":["long"]}, 51)["priorities"]) == ids["long"]
    heads, coverage = {}, {}
    for k in ids["mix-first"]:
        m = members[k]
        m.update(state="running", generation=1, milestones=[point(m["case"])])
        heads[k] = m
        coverage[k] = [1,12*2**20]
    board, detail = groups.progress_board(TASKS, heads, {}, sets, coverage)
    assert board["mix-first"]["through"] == 12 and len(detail["mix-first"]) == 4
    assert board["mix"]["through"] == 0
    assert len(r5_report.sampling_pairs(PLAN,packet)) == 8
    groups.milestone_gate(packet, "mix-first", 12)
    with pytest.raises(ValueError,match="仍缺"):
        groups.milestone_gate(packet, "mix", 12)
    one = members[next(iter(ids["mix-first"]))]
    one["control"] = "withdrawn"
    with pytest.raises(ValueError,match="仍缺"):
        groups.milestone_gate(packet, "mix-first", 12)
    one["control"] = "active"
    p = one["milestones"][0]
    p["coverage"] = "different"
    with pytest.raises(ValueError,match="覆盖不同"):
        groups.milestone_gate(packet, "mix-first", 12)
    p["nll_sum"] += 1
    with pytest.raises(ValueError,match="无效的里程碑"):
        groups.milestone_gate(packet, "mix-first", 12)


def test_journal_loss_then_resume_and_privacy(tmp_path,monkeypatch):
    from runqlib.work_ledger import Journal
    from runqlib.shared_io import atomic_json
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1]/"scripts/remote_site"))
    k,desc = next((k,t) for k,t in TASKS.items() if t["metadata"]["r4"]["stage"]=="exploration24")
    c = desc["metadata"]["r4"]["case"]
    spec = dict(schema="runq.workload.v1",id="sample",rolling=True,tasks=[dict(desc,after=[])])
    j=Journal(tmp_path/"work",spec)
    def grant(n):
        return dict(parts=[dict(node="private",slots=[[i,0] for i in range(n)])],
                    variant=next(v["id"] for v in desc["variants"] if v["chips"]==n),
                    eligible_at=100,seconds=300,start_fence=True)
    initial = grant(2)
    initial["parts"][0].update(labels=dict(program="18", executor="a"*40), peers=0)
    first = j.claim(j.get(k),"private",initial)
    assert j.start_group(first, ready_seen_at=101, grant_seen_at=100.5)
    folder = j.attempt(first)
    receipt = dict(task=k,generation=1,rank=0,variant=first["variant"],revision=20,
                   runq_commit="b"*40,resume="/private/path")
    atomic_json(folder/"application-r0.json", receipt)
    p = point(c)
    step = p["step"]
    atomic_json(folder/"progress-r0.json",dict(at=300,step=step+7,first_at=299,first_step=1))
    atomic_json(folder/"metrics/milestones.json",dict(task=k,generation=1,curve=[p],step=step,
             parent=c.get("parent_task"),plan_sha256=r5_return.digest(c),manifest_sha256="test"))
    checkpoint = dict(step=step,manifest=str(folder/"checkpoints"/str(step)/"complete.json"))
    loss = j.transition(j.get(k),"pending",reason="lost_participant",checkpoint=checkpoint)
    second = j.claim(loss,"other",grant(8))
    assert j.start_group(second)
    head = j.get(k)
    atomic_json(j.path/"authority/grants/private.json",dict(exit=True,reason="lease_expired",disposition="lost"))
    m=dict(generation=2, revision=head["revision"], contract=desc["metadata"], state="running",
           case=c,stage="exploration24",group="A",control="active")
    atomic_json(j.path/"authority/fleet.json",dict(resize_waits={
        k:{"1":{"window":[4,90]},"2":{"cross_speed":[5,121]}}}))
    evidence = telemetry.capture(j, {k:m})
    assert m["milestones"] == [p]
    assert "private" not in json.dumps([evidence,m["schedule"]])
    m["capacity_failures"] = [dict(generation=1,kind="unobserved_oom",tier=0)]
    packet=dict(members={k:m},scheduling=evidence,sampled_at=400)
    tables=r5_scheduling.scheduling_tables(packet)
    assert [(r["generation"],r["reason"],r["samples"],r["observed_wait_s"])
            for r in tables["resize_waits"]] == [(1,"window",4,90),(2,"cross_speed",5,121)]
    assert tables["sessions"][0]["release_status"] == "lost"
    assert tables["attempts"][0]["ack"]==100.5
    a, b = tables["attempts"]
    assert (a["worker_program"],a["executor"],a["program"],a["program_runq"],a["peers"]) == (
        18,"a"*12,20,"b"*12,0)
    assert (a["oom"], a["tier"]) == ("unobserved_oom",0) and "oom" not in b
    assert not {"worker_program","executor","program","program_runq"} & b.keys()
    atomic_json(folder/"application-r0.json", dict(receipt, generation=2))
    with pytest.raises(ValueError,match="开工回执与代次不同"):
        telemetry.capture(j, {k:m})
    r, = tables["resumptions"]
    assert (r["source_cards"],r["next_cards"],r["restore_generation"],r["observed_redo_steps"])==(2,8,1,7)
    assert "失联涉及 1 个会话" in r5_scheduling.summary(tables)
    before=site()
    before["members"]={k:m}
    after=deepcopy(before)
    after["members"][k]["schedule"][0]["session"]="another"
    with pytest.raises(ValueError,match="调度代次冲突"):
        r5_return.combine(before,after)
    after=deepcopy(before)
    after["members"][k]["schedule"][0]["program"]=18
    with pytest.raises(ValueError,match="调度代次冲突"):
        r5_return.combine(before,after)
    after=deepcopy(before)
    after["members"][k]["milestones"][0]["nll"]=3
    with pytest.raises(ValueError,match="里程碑冲突"):
        r5_return.combine(before,after)


def test_handover_matches_exact_generation():
    def case(history):
        return dict(case={"model_id":"m"},stage="s",group="g",schedule=history,
                    state="pending",control="active",generation=2)
    a = case([dict(g=1,ended=200,state="pending",yield_kind="priority",yield_step=5),
              dict(g=2,state="running",started=201)])
    b = case([dict(g=1,state="pending",victims={"a":1},via="priority",ended=205),
              dict(g=2,state="running",started=210)])
    tables=r5_scheduling.scheduling_tables(dict(members=dict(a=a,b=b),sampled_at=220))
    hand, = tables["handovers"]
    assert hand["fully_yielded_without_start"] and hand["started"] is None


def test_replay_excludes_empty_segments_and_uses_medians(tmp_path):
    from scripts.r5_replay import observed
    def row(mode, initial, target):
        return dict(case=dict(mode=mode, start_tokens=initial, target_tokens=target, update_tokens=2048),
                    schedule=[dict(cards=4,compute=x,first_step=1,step=2) for x in [600,5000,700]])
    packet = dict(schema=r5_return.FORMAT,batch=PLAN["batch"],
                  scheduling=dict(sessions=dict(old=[None,None,None], new=[1,2,4])),
                  members=dict(training=row("train",2048,6144), confirm=row("confirm",6144,6144),
                               empty=row("train",2048,2048)))
    path = tmp_path/"result.json.gz"
    r5_return.write(path,packet)
    assert observed(path)==dict(sessions=dict(new=[1,2,4]), times={"training":{4:700}})
    r5_return.write(path,dict(packet,partial=True))
    with pytest.raises(ValueError,match="全站小表"):
        observed(path)
