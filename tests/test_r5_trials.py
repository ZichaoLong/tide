"""Cross-model capacity and throughput checks do not advance a scientific cursor."""
import hashlib
import json
import os
import subprocess
import sys
import time

from pilotlab.r5_execution import apply_profiles
from scripts.remote_site import r4_dispatch, research_groups
from scripts.remote_site.r5_telemetry import Monitor
from scripts.remote_site.task_codes import short_code
from test_r4_train import ROOT, Station, small
from test_r5_groups import PLAN, TASKS


def test_read_only_tide_restore_one_to_two(tmp_path, monkeypatch):
    from runqlib.work_authority import singleton
    model = dict(family="tide", config=dict(d=64, memory="K", topology=dict(kind="lattice", n=2, depth=1)))
    c = small(model, id="train", study="R5", observe_mi=[], precision="fp32", mode="train",
              start_tokens=0, target_tokens=80, checkpoint_steps=1)
    task = dict(id="train", restart="checkpoint", checkpoint_keep=2, scope={}, metadata=dict(r4=dict(case=c)),
                variants=[dict(id=str(n), backend="npu", threads=1, chips=n, ram_mib=1024, seconds=30,
                               argv=["true"], hbm_mib="whole") for n in (1, 2)])
    apply_profiles(task, dict(family="tide", timing="settle", n=2, width=64, cohort="C", graph={"nodes":4}))
    s = Station(tmp_path, {}, monkeypatch, tasks=[task])
    monkeypatch.setenv("RUNQ_AUTHORITY_HOME", str(tmp_path / "host"))
    monkeypatch.setenv("RUNQ_COORDINATED","1")
    local = tmp_path / "local"
    local.mkdir()
    monkeypatch.setenv("RUNQ_HOME", str(local))
    inputs = s.inputs
    with singleton(s.root):
        v = next(x for x in task["variants"] if x["chips"]==1)
        s.grant = dict(variant=v["id"],parts=[dict(node="cpu", slots=[[0,0]])])
        monkeypatch.setenv("RUNQ_PARTICIPANTS",json.dumps(s.grant["parts"]))
        monkeypatch.setenv("TIDE_EXECUTION",v["env"]["TIDE_EXECUTION"])
        point = s.launch("train", kill_after_save=True)
        def snapshot():
            return {p.relative_to(s.root):hashlib.sha256(p.read_bytes()).digest()
                    for p in s.root.rglob("*") if p.is_file()}
        before = snapshot()
        area = local / "trial" / "run"
        area.mkdir(parents=True)
        w = next(x for x in task["variants"] if x["chips"]==2)
        req = dict(task="train",after=2, generation=1, step=1, variant=w["id"], token="test",
                   labels=dict(chip_model="B1",chip_capacity_mib="64000"))
        (area/"case.json").write_text(json.dumps([c,req]))
        cmd = [sys.executable,"-B","-c","""from pathlib import Path
import sys,json,os
from scripts.remote_site.trial_rank import measure
c,r=json.loads(Path('case.json').read_bytes())
receipt=measure(c,Path(sys.argv[1]),r)
Path(os.environ['RUNQ_RANK']+'.json').write_text(json.dumps(receipt))
""",str(inputs)]
        jobs = []
        try:
            for i in range(2):
                env = dict(os.environ, RUNQ_TASK="train", RUNQ_WORLD_SIZE="2", RUNQ_RANK=str(i),
                           RUNQ_GENERATION="0", RUNQ_VARIANT=w["id"], RUNQ_ATTEMPT_DIR=str(area),
                           RUNQ_DEVICE="cpu", RUNQ_THREADS="1", RUNQ_TRIAL_MANIFEST=point["manifest"],
                           TIDE_EXECUTION=w["env"]["TIDE_EXECUTION"])
                jobs.append(subprocess.Popen(cmd, cwd=area, env=env))
            for i,job in enumerate(jobs):
                assert job.wait(timeout=90)==0
                ack = json.loads((area/f"{i}.json").read_bytes())
                assert (ack["step"],ack["updates"],ack["rank"],ack["world"])==(1,3,i,2)
                assert ack["peak_mib"] is None and ack["seconds"] > 0
        finally:
            for job in jobs:
                if job.poll() is None:
                    job.kill()
                    job.wait()
        assert before == snapshot()
        assert not list(area.glob("checkpoints")) and not list(area.glob("result*.json"))
        out = s.launch("train")
        assert out["steps"] == 10 and out["tokens"] == 80
        assert sum(segment["updates"] for segment in out["resources"]["execution_segments"]) == 10


def field_fleet(tmp_path, monkeypatch, *, current=False, nodes=34, reverse=False):
    """Reported aggregates. Per-host layouts, rates, owners and capacities are hypotheses."""
    from types import SimpleNamespace
    from runqlib import workload
    from runqlib.work_resize import Resizes
    monkeypatch.syspath_prepend(str(ROOT/"scripts/remote_site"))
    keys = [next(k for k in TASKS if short_code(k)[2:6]==a) for a in ("9919","1058","22a3","d6b0")]
    now = time.time()-20
    tasks = {k:dict(TASKS[k],variants=[workload.variant(v) for v in TASKS[k]["variants"]]) for k in keys}
    j = SimpleNamespace(identity="sim", key_namespace="sim", path=tmp_path, config=dict(lease_seconds=600,tasks=tasks),
                        cache={}, revision=2, control=SimpleNamespace(controls={k:dict(status="active") for k in keys}))
    m = SimpleNamespace(policy=SimpleNamespace(now=now,pressure=False,ready=set(),inflight=0,cap=4,hints={},reports={},
                        delay=60,advice={},loss_rate=0,provider=SimpleNamespace(design=PLAN["design"])),
                        grant=lambda sid:grants.get(sid,{}), fresh={}, waits={}, resize=Resizes(j),
                        publish=lambda sid,g:grants.update({sid:g}))
    grants, placement, readings = {}, {}, {}
    full = 11 if current else 9
    layout = [0]*11 + [2]*3 + [4]*6 + [6]*2 + [8]
    if current:
        layout = (layout * (1+nodes//23))[:nodes-full]
        if reverse:
            layout.reverse()
    for i,free in enumerate([0]*full+layout):
        sid = str(i)
        labels = dict(chip_model="910B2" if i<full else "910B1",chip_capacity_mib="65536",program="24")
        if current:
            labels.update(reception_tiles="1",release_picker="1",implementation="r5",executor="archived")
        seen, parts = {}, []
        n = dict(id=sid,start_fence=True,grant_seen="old",seq=19,labels=labels,group_seen=seen,
                 threads=64,ram_mib=256*1024,drain=False,
                 chips=[dict(board=b,physical=b,peers=int(b<8-free),free_mib=62000) for b in range(8)])
        claimed = (8,2,1,1)[i] if current and i<4 else 1
        if current and i in (9,10):
            labels.update(program="25",executor="native")
            n.update(trial_entry=r4_dispatch.trial_entry())
        for c in [0,*range(claimed,8-free)] if free!=8 else []:
            k = keys[i] if not c and i<4 else f"busy-{i}-{c}"
            part = dict(labels=labels,slots=[[x,x] for x in range(claimed)] if c==0 else [[c,c]],node=sid)
            row = dict(task=k,owner=sid,parts=[part],generation=5,revision=16,state="running",started_at=now-8000)
            parts.append((row,0,part))
            seen[k] = 5
            if k in keys:
                v = next(v for v in tasks[k]["variants"] if v["chips"]==claimed)
                row["variant"] = v["id"]
                j.cache[k] = row
                case = tasks[k]["metadata"]["r4"]["case"]
                span = case["target_tokens"] - case["start_tokens"]
                readings[k,5] = case["start_tokens"]+int(.4*span), span/v["seconds"]
        m.policy.reports[sid] = n
        m.fresh[sid] = time.monotonic()
        placement[sid] = parts
        grants[sid] = dict(tasks=list(seen),dispatch="old")
    m.policy.hints = r4_dispatch.summarize(tasks,j.cache,PLAN["design"],readings)
    return j,m,placement,grants,keys


def test_field_distribution(tmp_path, monkeypatch, capsys):
    from runqlib.shared_io import atomic_json
    from scripts import tide_now
    j,m,placement,grants,keys=field_fleet(tmp_path,monkeypatch)
    now=m.policy.now
    def tick():
        m.policy.now += 16
        m.resize.advance(m,j.cache,m.policy.reports,placement)
    tick()
    assert m.resize.reasons=={"trial_worker":4} and not m.resize.active
    Monitor(j).sample(m)
    research_groups.show_long(tmp_path,False)
    text = capsys.readouterr().out
    assert text.count("等025试跑实例")==4 and "12/9/1" in text and "空 50/184" in text and "空 0/72" in text
    for i in range(20,32):
        m.policy.reports[str(i)].update(trial_entry=r4_dispatch.trial_entry())
        m.policy.reports[str(i)]["labels"].update(program="25")
    tick()
    sizes = []
    for _ in range(4):
        k, rec = next((k,r) for k,r in m.resize.active.items() if r["phase"]=="trial")
        assert k not in grants[rec["target"]]["tasks"]
        assert k in grants[rec["source"]]["tasks"]
        sizes.append(rec["after"])
        target = m.policy.reports[rec["target"]]
        target["grant_seen"] = rec["token"]
        target["trial_ack"] = dict(token=rec["token"],signature=rec["signature"], reason="running")
        tick()
        assert rec["phase"]=="trial"
        target["trial_ack"].update(reason="ok",step=50,seconds=rec["cross_s"]/3,updates=3,peak_mib=48000)
        tick()
        assert m.resize.active[k]["phase"]=="reserve"
        tick()
    assert sizes==[8,4,4,4]
    assert len(m.resize.held)==4 and not list(tmp_path.rglob("yield.json"))
    assert m.resize.totals["trial_ok"]==4 and not m.resize.totals["progress"]
    Monitor(j).sample(m)
    atomic_json(tmp_path/"authority/status.json",dict(at=now,seq=11,revision=25, resize=dict(enabled=True,
                active=m.resize.active,totals=m.resize.totals)))
    atomic_json(tmp_path/"coordinator-brief.json",dict(total=552,sampled_at=now,idle_chips=50,visible_chips=256,
                                                     recent_nodes=32,counts=dict(running=65)))
    research_groups.show_long(tmp_path, False)
    tide_now.summary(tmp_path)
    out = capsys.readouterr().out
    assert "试跑实例 12" in out and "通过 4" in out and "跨型→910B1 8卡" in out and "折后2.40倍" in out
