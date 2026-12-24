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


def fragmented_fleet(root, extra=0, free_on_source=False, *, movable=False):
    """Use the reported counts. Hosts, tenants, labels, rates and source locations are synthetic."""
    from runqlib import workload
    from runqlib.work_resize import Resizes
    now = time.time() - 45
    keys = [next(k for k in TASKS if short_code(k)[2:6] == prefix)
            for prefix in ("9919", "1058", "d6b0", "22a3")]
    tasks = {k:dict(TASKS[k], variants=[workload.variant(v) for v in TASKS[k]["variants"]]) for k in keys}
    labels = dict(chip_model="B", chip_capacity_mib="65536", program="22")
    free = [0]*19 + [2]*5 + [4]*4 + [6]*3 + [7] + [8]*extra
    if free_on_source:
        free[0], free[31] = free[31], free[0]
    assert sum(free) == 51 + extra*8 and len(free) == 32 + extra
    nodes, grants, placed, heads, hints = {}, {}, {}, {}, {}
    for i, count in enumerate(free):
        key = str(i)
        parts = placed[key] = []
        seen = {}
        for chip in range(8-count):
            name = keys[i] if chip == 0 and i < len(keys) else f"tenant-{i}-{chip}"
            part = dict(node=key, slots=[[chip,chip]], labels=labels)
            row = dict(task=name, generation=7, state="running", parts=[part], owner=key, started_at=now-6000)
            parts.append((row, 0, part))
            seen[name] = 7
            if name in tasks:
                v = next(v for v in tasks[name]["variants"] if v["chips"]==1)
                row["variant"] = v["id"]
                heads[name] = row
                hints[name] = dict(generation=7, step=600, fraction=.4, remaining_s=.6*v["seconds"], basis="declared")
        grants[key] = dict(tasks=sorted(seen), dispatch="old")
        nodes[key] = dict(id=key, labels=labels, start_fence=True, drain=False, threads=64, ram_mib=256*1024,
                          grant_seen="old", group_seen=seen, chips=[
                            dict(board=n, physical=n, peers=int(n<8-count), free_mib=62000) for n in range(8)])
    ready = set([k for k,t in TASKS.items() if k not in tasks and t["priority"]<=45][:7])
    assert len(ready) == 7
    tasks.update({k:TASKS[k] for k in ready})
    controls = {k:dict(status="active") for k in tasks}
    j = SimpleNamespace(cache=heads, config=dict(tasks=tasks, lease_seconds=600), revision=5,
                        identity="field", key_namespace="field", path=root, control=SimpleNamespace(controls=controls))
    if movable:
        from runqlib.work_node import job_key
        ordinary = iter(k for k,t in TASKS.items() if k not in tasks and t["priority"] == 15
                        and t.get("scale", {}).get("migrate") is False)
        # A plausible population, not inferred from the free-card histogram.
        # Three 2-rank jobs and a single-rank job occupy four separate hosts.
        for i in range(28, 32):
            name, k = str(i), next(ordinary)
            t = tasks[k] = dict(TASKS[k], variants=[workload.variant(v) for v in TASKS[k]["variants"]])
            v = next(v for v in t["variants"] if v["chips"] == 8-free[i])
            part = dict(node=name, slots=[[n,n] for n in range(v["chips"])], labels=labels,
                        max_workers=1, threads=v["threads"]*v["chips"], ram_mib=v["ram_mib"]*v["chips"], hbm_mib=1)
            row = heads[k] = dict(state="running", generation=7, task=k, variant=v["id"], owner=name,
                                  started_at=now-6000, parts=[part])
            placed[name] = [(row,0,part)]
            controls[k] = dict(status="active")
            nodes[name]["group_seen"] = {k:7}
            grants[name]["tasks"] = [k]
            for chip in nodes[name]["chips"][:v["chips"]]:
                chip.update(exclusive=True, worker_caps=[1], jobs=[job_key(j,row,0)])
            case = t["metadata"]["r4"]["case"]
            hints[k] = r4_dispatch.summarize({k:t}, {k:row}, PLAN["design"],
                        {(k,7):(case["start_tokens"]+case["update_tokens"]*20, None)})[k]
            assert hints[k]["relocatable"]
            hints[k].update(remaining_s=3*3600, unlock=0)
    policy = SimpleNamespace(now=now, hints=hints, ready=ready, advice={}, pressure=False, cap=4, inflight=0,
                             provider=SimpleNamespace(design=PLAN["design"]), reports=nodes, loss_rate=0, delay=80)
    manager = SimpleNamespace(resize=Resizes(j), policy=policy, grant=grants.get, waits={},
                              publish=grants.__setitem__, fresh={k:time.monotonic() for k in nodes})
    for i in range(4):
        policy.now = now + 15*i
        manager.resize.advance(manager, heads, nodes, placed)
    return manager


def test_fragmented_fleet_movable(tmp_path, monkeypatch, capsys):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts/remote_site"))
    manager = fragmented_fleet(tmp_path, movable=True)
    active = manager.resize.active
    growing = [r for r in active.values() if r["mode"] == "compact"]
    movers = [r for r in active.values() if r["mode"] == "relocate"]
    assert len(growing) == len(movers) == 4
    assert len(manager.resize.held) == 8
    assert manager.resize.inflight == 4
    assert {r["target"] for r in growing} == {"28", "29", "30", "31"}
    assert all(r["phase"] == "prepare" and r["after"] == 8 for r in growing)
    assert sorted(r["after"] for r in movers) == [1,2,2,2]
    assert all(r["after"] == r["before"] and r["leader"] in active for r in movers)
    assert 51 - sum(r["after"]-r["before"] for r in active.values()) == 23
    Monitor(manager.resize.j).sample(manager)
    sample = json.loads((tmp_path/"authority/research-progress.json").read_bytes())
    assert len(sample["long"]) == len(sample["relocations"]) == 4
    assert not sample["long"].keys() & sample["relocations"].keys()
    research_groups.show_long(tmp_path, False)
    out = capsys.readouterr().out
    assert out.count("整理 0/1") == out.count("等宽接续 目标待确认") == 4
    assert "另列 4 项等宽接续" in out
    assert not list(tmp_path.rglob("yield.json"))
    assert "原地扩卡" in research_groups.arrangement(dict(reason="release", mode="local",after=8))


def test_summary_distinguishes_movers(tmp_path, capsys):
    from runqlib.shared_io import atomic_json
    from scripts import tide_now
    now = time.time()
    resize = dict(enabled=True, active={"k":dict(mode="compact"), "m":dict(mode="relocate")},
                  totals=dict(progress=6, local_progress=1, compact_progress=2, relocate_progress=4))
    atomic_json(tmp_path/"authority/status.json", dict(seq=1, at=now, revision=24, resize=resize))
    atomic_json(tmp_path/"coordinator-brief.json", dict(total=552, sampled_at=now, idle_chips=51,
                visible_chips=256, recent_nodes=32, counts=dict(running=65)))
    tide_now.summary(tmp_path)
    line = next(s for s in capsys.readouterr().out.splitlines() if s.startswith("扩卡"))
    assert all(t in line for t in ("推进 6", "原地 1", "整理后 2", "等宽接续 4"))
    assert line.count("在途 1") == 2


@pytest.mark.parametrize("extra,free_on_source,expected", [
    (0,False,[4,4,4,4]), (0,True,[4,4,4,4]), (2,False,[8,8,4,4]), (4,False,[8,8,8,8])])
def test_fragmented_fleet(tmp_path, monkeypatch, capsys, extra, free_on_source, expected):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts/remote_site"))
    manager = fragmented_fleet(tmp_path, extra, free_on_source)
    moves = list(manager.resize.active.values())
    assert [r["after"] for r in moves] == expected
    assert len({r["target"] for r in moves}) == 4
    for k,r in manager.resize.active.items():
        target = r["target"]
        assert target != manager.resize.j.cache[k]["owner"]
        assert manager.grant(target)["tasks"] == sorted(manager.policy.reports[target]["group_seen"])
        assert manager.grant(target)["dispatch"] == r["token"]
        assert all(not manager.policy.reports[target]["chips"][b]["peers"] for b,_ in r["slots"])
        if r["after"] == 4:
            assert len(r["residents"]) == 4
    if not extra and not free_on_source:
        assert moves[0]["groups"] == {"2":13,"4":8,"8":0}
        assert 51 - sum(r["after"] - r["before"] for r in moves) == 39
        Monitor(manager.resize.j).sample(manager)
        research_groups.show_long(tmp_path, False, ["9919", "1058", "d6b0", "22a3"])
        out = capsys.readouterr().out
        assert "13/8/0" in out and out.count("→4卡（原有4项）") == 4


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
        assert not hint.get("relocatable")
