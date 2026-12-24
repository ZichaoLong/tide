"""Reported fleet totals with hypothetical slots, checkpoints and throughput."""

import json
import time

import pytest

from scripts.remote_site import r4_dispatch, research_groups, trial_bridge
from scripts.remote_site.r5_telemetry import Monitor
from scripts.r5_scheduling import scheduling_tables
from test_r5_trials import field_fleet


def prepare(tmp_path, monkeypatch, n=34, reverse=False):
    from runqlib.work_policy import critical_path
    from runqlib.work_aux import Bridge
    from runqlib.work_ledger import Journal

    j, m, placement, grants, keys = field_fleet(tmp_path, monkeypatch, current=True, nodes=n, reverse=reverse)
    m.policy.length = critical_path(j.config["tasks"], j.cache, m.policy.hints)
    template = [dict(t, after=[]) for t in j.config["tasks"].values()]
    aux = Journal(j.path / "bridge", dict(schema="runq.workload.v1", id="sample", rolling=True, tasks=template))
    m.bridge = Bridge(
        aux,
        trial_bridge.COMMAND,
        r4_dispatch.trial_entry(),
        "fixture",
        lambda labels: trial_bridge.compatible(labels, dict(implementation="r5")),
        warm_s=0,
    )
    m.resize.recent[keys[1]] = [m.policy.now - 1800]
    m.resize.last[keys[1]] = [m.policy.now - 1800, 1, "progress"]
    m.resize.outcomes[keys[1]] = dict(mode="local", before=1, after=2, outcome="progress")
    m.advanced = False

    def tick():
        m.policy.now += 16
        if m.advanced:
            for node in m.policy.reports.values():
                node["seq"] += 1
                node.pop("bridge_warming", None)
                m.bridge.offer(node)
        m.resize.advance(m, j.cache, m.policy.reports, placement)

    return j, m, grants, keys, tick


def test_legacy_capacity_on_live_shape(tmp_path, monkeypatch, capsys):
    from runqlib.shared_io import atomic_json

    j, m, grants, keys, tick = prepare(tmp_path, monkeypatch)
    tick()
    assert not m.resize.active and m.resize.reasons["trial_worker"] == 2
    m.advanced = True
    tick()
    assert m.resize.reasons["bridge_warming"] == 2
    tick()
    assert len(m.resize.active) == 1
    k, r = next(iter(m.resize.active.items()))
    assert k in keys[2:] and r["after"] == 8 and r["phase"] == "trial"
    assert r["labels"]["chip_model"] == "910B1" and r["aux"] == m.bridge.key
    assert k not in grants[r["target"]]["tasks"] and k in grants[r["source"]]["tasks"]
    assert m.resize.joint["reason"] == "joint" and m.resize.joint["count"] == 2
    assert m.resize.reviews[keys[1]]["reason"] == "cooldown"
    assert keys[0] not in m.resize.reviews
    # Monitor's clock runs on the mount host.
    monkeypatch.setattr(time, "time", lambda: m.policy.now)
    Monitor(j).sample(m)
    research_groups.show_long(tmp_path, False)
    text = capsys.readouterr().out
    assert "空 50/184" in text and "空 0/88" in text and "12/9/1" in text
    assert "兼容 23" in text and "上次原地1→2已推进" in text and "兼容试跑待接" in text
    target = m.policy.reports[r["target"]]
    target["grant_seen"] = r["token"]
    tick()
    area = m.bridge.j.attempt(m.bridge.current())
    for i in range(8):
        atomic_json(area / "ready" / str(i), dict(node=target["id"], rank=i))
    m.bridge.next_poll = 0
    tick()
    for i in range(8):
        atomic_json(
            area / f"rank-{i}.json",
            dict(
                rank=i, step=71, world=8, token=r["token"], seconds=r["cross_s"] / 4, peak_mib=48000, updates=3
            ),
        )
    atomic_json(area / "node-0.json", dict(state="completed"))
    m.bridge.next_poll = 0
    tick()
    assert m.resize.active[k]["phase"] == "reserve"
    assert not list(tmp_path.rglob("yield.json"))
    assert not m.resize.totals["progress"]
    tick()
    assert len(m.resize.trial_slots) == 1 and len(m.resize.held) == 2
    other = next(a for key, a in m.resize.active.items() if key != k)
    assert other["after"] == 4 and other["target"] != r["target"]
    # A legacy receiver closing local leases can miss one inventory pulse.
    # Do not signal the source or substitute other slots while waiting.
    active = m.resize.active[k]
    target["grant_seen"] = active["token"]
    target["chips"] = target["chips"][:4]
    tick()
    assert active["gap_pulses"] == 1
    assert not list(tmp_path.rglob("yield.json"))
    Monitor(j).sample(m)
    research_groups.show_long(tmp_path, False)
    assert "待复核原卡位" in capsys.readouterr().out


@pytest.mark.parametrize("size,reverse", [(32, False), (64, True), (200, False)])
def test_bounded_review(size, reverse, tmp_path, monkeypatch):
    j, m, grants, keys, tick = prepare(tmp_path, monkeypatch, size, reverse)
    m.advanced = True
    tick()
    tick()
    assert len(m.resize.trial_slots) == 1
    rec = next(iter(m.resize.active.values()))
    assert rec["after"] in (4, 8) and rec["target"] != rec["source"]
    assert m.resize.joint["offers"] <= 2 * 13 * 3
    assert not list(tmp_path.rglob("yield.json"))
    m.policy.pressure = True
    tick()
    assert not m.resize.active and not list(tmp_path.rglob("yield.json"))


def test_pilot_evidence(tmp_path, monkeypatch):
    from runqlib.shared_io import atomic_json

    j, m, _, keys, _ = prepare(tmp_path, monkeypatch)
    k = keys[1]
    row = j.cache[k]
    task = j.config["tasks"][k]
    v = next(v for v in task["variants"] if v["id"] == row["variant"])
    profile = json.loads(v["env"]["TIDE_EXECUTION"])
    meta = dict(task=k, generation=row["generation"], variant=v["id"])
    row["parts"][0].update(peers=0, max_workers=1)
    now = m.policy.now
    update = task["metadata"]["r4"]["case"]["update_tokens"]
    progress = dict(
        first_step=11,
        step=18,
        at=now,
        saved_tokens=16 * update,
        retries=0,
        micro=profile["rows"],
        mode=profile["mode"],
        tier=profile["tier"],
        tile=profile["tile"],
    )
    atomic_json(tmp_path / "progress-r0.json", progress)
    atomic_json(
        tmp_path / "application-r0.json",
        dict(meta, diagnostic=False, implementation="r5", source_sha256="hash"),
    )
    group = dict(
        step=16, generation=row["generation"], world=2, variant=v["id"], ranks=[dict(rank=0), dict(rank=1)]
    )
    atomic_json(tmp_path / "checkpoints/16/complete.json", group)
    samples = [
        dict(
            rank=i,
            physical_chip=i,
            missing_process_samples=0,
            external_seen=0,
            max_peer_processes=0,
            max_queue_peers=0,
            samples=60,
            max_sample_gap_seconds=6,
            last_sample=now,
            first_sample=now - 300,
            peak_hbm_bytes=2**20 * 48000,
        )
        for i in range(2)
    ]
    atomic_json(
        tmp_path / "node-0.json", dict(state="running", request=dict(metadata=meta), rank_observations=samples)
    )

    def sample(ts):
        return r4_dispatch.stable_pilot(tmp_path, task, row, "hash", ts)

    assert sample(now)["saved"] == 16 and sample(now + 180) is None
    for change in (dict(retries=1), dict(tile=-1), dict(first_step=12)):
        atomic_json(tmp_path / "progress-r0.json", dict(progress, **change))
        assert sample(now) is None
    atomic_json(tmp_path / "progress-r0.json", progress)
    atomic_json(tmp_path / "checkpoints/16/complete.json", dict(group, ranks=[dict(rank=0)]))
    assert sample(now) is None


def test_scheduling_decodes_latest_real_result():
    history = [
        dict(g=1, step=9, first_step=1, compute=90, capacity_extension=True),
        dict(g=2, step=19, first_step=10, compute=25, restore=9, via="resize"),
    ]
    member = dict(
        case=dict(model_id="test"), state="running", group="E", stage="train", generation=2, schedule=history
    )
    stats = dict(
        trials=[dict(task="a", reason="ok", route="bridge")],
        comparisons=[dict(task="a", count=2)],
        outcomes=dict(a=dict(generation=1, outcome="progress")),
    )
    table = scheduling_tables(dict(members=dict(a=member), scheduling=stats))
    assert table["resize_outcomes"][0]["compute_speedup"] == 4
    assert table["trials"] == stats["trials"] and table["resize_comparisons"] == stats["comparisons"]


def test_budget_and_priority(tmp_path, monkeypatch):
    from runqlib import work_joint

    j, m, _, keys, tick = prepare(tmp_path, monkeypatch)
    m.advanced = True
    # Shorter task has explicit priority. Neither a tight search budget nor a
    # longer competitor can force it to give up that priority.
    preferred = keys[-1]
    j.config["tasks"][preferred]["priority"] = 1000000
    m.policy.hints[preferred]["remaining_s"] = 10 * 3600
    m.policy.length[preferred] = 10 * 3600
    tick()
    monkeypatch.setattr(work_joint, "BUDGET_S", 0)
    tick()
    assert m.resize.joint["reason"] == "budget"
    assert list(m.resize.active) == [preferred]
    assert not list(tmp_path.rglob("yield.json"))


@pytest.mark.parametrize("free,chosen", [(1, None), (2, 2), (4, 4)])
def test_partial_only(free, chosen, tmp_path, monkeypatch):
    j, m, _, _, tick = prepare(tmp_path, monkeypatch)
    m.advanced = True
    for node in m.policy.reports.values():
        if node["labels"]["chip_model"] == "910B1":
            for chip in node["chips"][:-free]:
                chip["unavailable"] = True
    tick()
    tick()
    assert next((r["after"] for r in m.resize.active.values()), None) == chosen
    assert not list(tmp_path.rglob("yield.json"))
