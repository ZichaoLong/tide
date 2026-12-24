"""Replay the frozen R5 long jobs against a synthetic fleet. No accelerator or service."""
import json
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from pilotlab.r4_campaign import task
from scripts.remote_site import r4_dispatch, research_groups
from scripts.remote_site.r5_telemetry import Monitor
from scripts.remote_site.task_codes import short_code
from test_r5_groups import PLAN, TASKS


@pytest.mark.parametrize("instances", [32, 64, 200])
def test_recoveries_with_empty_groups(tmp_path, monkeypatch, capsys, instances):
    from runqlib import workload
    from runqlib.shared_io import atomic_json
    from runqlib.work_resize import Resizes
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts/remote_site"))
    now = 1000000
    monkeypatch.setattr("time.time", lambda: now)
    all_tasks = dict(TASKS)
    for seed in PLAN["formal_seeds"]:
        t = task(PLAN, "formal96", "E-d128-n32-two-settle", seed=seed)
        all_tasks[t["id"]] = t
    ids = {short_code(k)[2:6]:k for k in all_tasks if short_code(k)[2:6] in
           {"9919", "6a8e", "0847", "4403", "5dcd"}}
    old, long, formal, wide, other = (ids[p] for p in ("9919", "6a8e", "0847", "4403", "5dcd"))
    tasks = {k:dict(all_tasks[k], variants=[workload.variant(v) for v in all_tasks[k]["variants"]])
             for k in ids.values()}
    controls = {k:dict(status="active") for k in tasks}
    hints = {}
    states = {}
    labels = dict(chip_model="B", chip_capacity_mib="65536", program="21")
    def node(i):
        return dict(id=str(i), drain=False, start_fence=True, threads=96, ram_mib=256*1024,
                    labels=dict(labels, chip_model="A") if i == 0 else labels,
                    chips=[dict(board=x, physical=x, free_mib=62000, peers=int(i<instances-8))
                           for x in range(8)])
    nodes = {str(i):node(i) for i in range(instances)}
    for i, (k, n, hours, age) in enumerate([(old,1,133,92),(long,1,105,90),(formal,1,85,97),
                                            (wide,8,103,97),(other,1,4,91)]):
        v = next(v for v in tasks[k]["variants"] if v["chips"] == n)
        states[k] = dict(state="running", generation=7, task=k, variant=v["id"], owner=str(i),
                         started_at=now-age*60, parts=[dict(labels=nodes[str(i)]["labels"])])
        hints[k] = dict(generation=7, step=600, fraction=.35, remaining_s=hours*3600,
                        basis="live", sample_at=now, cross_source_s=hours*3600/.65)
    j = SimpleNamespace(cache=states, config=dict(tasks=tasks, lease_seconds=600), revision=5,
                        path=tmp_path, identity="example", control=SimpleNamespace(controls=controls))
    policy = SimpleNamespace(now=now, hints=hints, ready=set(), pressure=False, cap=4, inflight=0,
                             provider=SimpleNamespace(design=PLAN["design"]), reports=nodes,
                             loss_rate=0, delay=80)
    atomic_json(tmp_path/"authority/resizes.json", dict(batch=j.identity,
            last={k:[now-6000,2,"progress"] for k in (old,long)},
            history=[[t,k,3,"progress",1,8] for k in (old,long) for t in (now-16000,now-6000)]))
    resize = Resizes(j)
    grants = {}
    manager = SimpleNamespace(resize=resize, policy=policy, grant=lambda k:grants.get(k, {}),
                              publish=lambda k,v:grants.update({k:v}), fresh={})
    placement = {str(i):1 for i in range(instances-8)}
    resize.advance(manager, states, nodes, placement)
    assert resize.reviews[old]["reason"] == "cross_capacity"
    assert resize.reviews[old]["same"] == 0
    assert resize.active[long]["after"] == resize.active[long]["same"] == 8
    assert resize.reviews[formal]["reason"] == "next_turn"
    assert wide not in resize.active
    monitor = Monitor(j)
    monitor.sample(manager)
    review = json.loads((tmp_path/"authority/research-progress.json").read_bytes())["long"]
    assert review[wide]["reason"] == "adequate"
    assert review[long]["reason"] == "reserve"
    assert review[old]["reason"] == "cross_capacity"
    research_groups.show_long(tmp_path, False, ["t-6a8e", "9919", "4403", "abcd"])
    out = capsys.readouterr().out
    assert "t-6a8ea48b1166" in out and "同型空组" in out and "目标待确认" in out
    assert "跨型缺目标显存验收" in out and "卡数已合适" in out and "abcd" in out
    assert "t-0847432f5b4c" not in out
    # The next decision must not reuse a held group, even without an ack yet.
    now += 35
    policy.now = now
    manager.fresh = {k:time.monotonic() for k in nodes}
    resize.advance(manager, states, nodes, placement)
    assert resize.active[formal]["after"] == 4
    assert resize.active[formal]["same"] == 7
    assert len(grants) == 2 and resize.active[long]["target"] != resize.active[formal]["target"]
    monitor.sample(manager)
    assert monitor.resize_waits[old]["7"]["cross_capacity"] == [2,35]
    stale = dict(states[old],generation=8)
    assert monitor.resize_detail(manager, old, stale, 1, 8, "running", now)["reason"] == "no_review"
    assert "8" not in monitor.resize_waits[old]
    assert monitor.resize_detail(manager, old, states[old], 1, 8, "running", now+95)["reason"] == "no_review"
    assert "余14分" in research_groups.arrangement(dict(reason="window", wait_s=790))
    assert "余2分" in research_groups.arrangement(dict(reason="backoff", wait_s=79))


def test_cross_speed_is_opt_in_only_with_current_live_rate():
    k = next(k for k in TASKS if short_code(k) == "t-99196fb6a6ba")
    t = TASKS[k]
    c = t["metadata"]["r4"]["case"]
    head = dict(state="running", generation=4, variant=t["variants"][0]["id"])
    for gen, rate, enabled in ((3, 5, False), (4, None, False), (4, 5, True)):
        hint = r4_dispatch.summarize({k:t}, {k:head}, PLAN["design"],
                                     {(k,gen):(c["start_tokens"]+c["update_tokens"],rate)})[k]
        assert ("cross_source_s" in hint) == enabled
