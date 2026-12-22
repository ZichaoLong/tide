"""Capacity, precision and accounting checks with real CPU optimizer updates."""

from copy import deepcopy
import json
import os
import subprocess
import sys

import pytest

from pilotlab.r4_campaign import initial_tasks, following, task
from pilotlab.r5_execution import RowTrial, decode, encode, apply_profiles
from scripts.remote_site.result_contract import check_execution
from test_r4_train import Station, small, ROOT

PLAN = json.loads((ROOT / "docs/evidence/r5/research.json").read_bytes())


def test_all_registered_widths_and_tiers():
    for desc in initial_tasks(PLAN):
        case = desc["metadata"]["r4"]["case"]
        variants = desc["variants"]
        ids = {v["id"] for v in variants}
        assert len(variants) == len(ids)
        assert desc["capacity"]["concurrent"] == 2
        tiers = {v["memory_level"] for v in variants}
        assert tiers == set(range(desc["capacity"]["attempts"] - 2))
        assert {v["chips"] for v in variants if v["memory_level"] == 0} == {
            n for n in (1, 2, 4, 8) if n * case["sequence_length"] <= case["update_tokens"]
        }
        seen = set()
        for v in variants:
            assert set(v["restore_from"]) == ids
            p = decode(v["env"]["TIDE_EXECUTION"])
            assert p["tier"] == v["memory_level"]
            if p["compare"]:
                assert p["tier"] == 0 and p["rows"] > 1 and case["target_tokens"] >= 2**20
            shape = v["chips"], p["rows"], p["mode"], p["tile"]
            assert shape not in seen
            seen.add(shape)
            if p["tier"] == max(tiers):
                assert p["rows"] == 1
                if desc["metadata"]["r4"]["family"] == "tide":
                    assert p["mode"] == "regions"
        assert {v["memory_level"] for v in variants if v["chips"] == 1} == tiers
    parent = task(PLAN, "formal96", "E-d256-n64-binary-timed", seed=5101)
    confirm = following(PLAN, parent, "confirmation", confirm=True, target=PLAN["stages"]["formal96"])
    assert confirm["capacity"]["key"] != parent["capacity"]["key"]
    assert {decode(v["env"]["TIDE_EXECUTION"])["mode"] for v in confirm["variants"]} == {"none"}


def test_trial_and_scope_are_checkpointed():
    p = dict(rows=16, eval=8, mode="none", tile=32, tier=0, compare=True)
    for invalid in [dict(rows=0), dict(tile=3), dict(mode="bad"), dict(tier=-1), dict(compare=1)]:
        with pytest.raises(ValueError):
            decode(encode(dict(p, **invalid)))
    for fast, selected in ((0.8, 16), (0.99, 8)):
        progress = {}
        labels = {"chip_model": "910B1"}
        for n, duration in enumerate((30, fast, fast, 20, 1, 1)):
            t = RowTrial(p, 2, labels, progress)
            assert t.next() == (16 if n < 3 else 8)
            assert t.record(duration, 2048) == (n == 5)
            progress = deepcopy(progress)
        assert RowTrial(p, 2, labels, progress).next() == selected
        assert RowTrial(p, 2, {"chip_model": "910B2"}, progress).entry["samples"] == []
        assert RowTrial(p, 1, labels, progress).entry["samples"] == []


def test_width_estimates_distinguish_saturation_and_scaling():
    from pilotlab.r5_execution import speedup

    c = dict(sequence_length=128, update_tokens=2048)
    heavy = PLAN["rows"]["E-d256-n64-binary-timed"]
    moe = PLAN["rows"]["A-d256-l6-f4-e8-k2"]
    assert speedup(heavy, c, 8) == 6
    assert speedup(moe, c, 8) == speedup(moe, c, 1)
    assert speedup(moe, dict(c, update_tokens=8192), 8) > 1
    longest = task(PLAN, "exploration24", "E-d256-n64-binary-timed")
    assert longest["priority"] == 50
    assert longest["priority"] < task(PLAN, "probe", "E-d256-n64-binary-timed")["priority"]


def test_trial_decision_restores_with_no_retiming(tmp_path, monkeypatch):
    from runqlib.work_authority import singleton

    model = dict(family="transformer", d=16, heads=2, layers=1, ffn_width=24, window=8)
    c = small(
        model,
        id="train",
        study="R5",
        observe_mi=[],
        precision="fp32",
        mode="train",
        start_tokens=0,
        target_tokens=64,
        checkpoint_steps=999,
    )
    p = dict(rows=2, eval=2, mode="none", tile=32, tier=0, compare=True)
    variant = dict(
        id="t",
        backend="npu",
        threads=1,
        chips=1,
        ram_mib=1024,
        seconds=30,
        argv=["true"],
        hbm_mib="whole",
        env=dict(TIDE_EXECUTION=encode(p)),
    )
    desc = dict(
        id="train",
        restart="checkpoint",
        checkpoint_keep=2,
        metadata=dict(r4=dict(case=c)),
        variants=[variant],
    )
    s = Station(tmp_path, {}, monkeypatch, tasks=[desc])
    monkeypatch.setenv("RUNQ_AUTHORITY_HOME", str(tmp_path / "host"))
    monkeypatch.setenv("RUNQ_COORDINATED", "1")
    local = tmp_path / "local"
    local.mkdir()
    monkeypatch.setenv("RUNQ_HOME", str(local))
    s.grant = dict(variant="t", parts=[dict(node="cpu", slots=[[0, 0]])])
    monkeypatch.setenv("RUNQ_PARTICIPANTS", json.dumps(s.grant["parts"]))
    monkeypatch.setenv("TIDE_EXECUTION", encode(p))
    with singleton(s.root):
        assert s.launch("train", kill_after_save=True)["step"] == 6
        out = s.launch("train")
    assert check_execution(desc, out, "t", 2, 1) == p
    trials = list(out["resources"]["row_trials"].values())
    assert len(trials) == 1 and len(trials[0]["samples"]) == 6
    assert out["resources"]["execution_segments"][-1]["key"] == ["train", 2, "t", trials[0]["selected"]]
    trials[0]["selected"] = 3 - trials[0]["selected"]
    with pytest.raises(ValueError, match="microbatch"):
        check_execution(desc, out, "t", 2, 1)


def test_recovery_switches_width_and_recomputation_without_changing_recipe(tmp_path, monkeypatch):
    from runqlib.work_authority import singleton

    model = dict(family="tide", config=dict(d=64, memory="K", topology=dict(kind="lattice", n=2, depth=1)))
    c = small(
        model,
        id="train",
        study="R5",
        observe_mi=[],
        precision="fp32",
        mode="train",
        start_tokens=0,
        target_tokens=64,
        checkpoint_steps=1,
    )
    desc = dict(
        id="train",
        restart="checkpoint",
        checkpoint_keep=2,
        scope={},
        metadata=dict(r4=dict(case=c)),
        variants=[
            dict(
                id=str(n),
                backend="npu",
                threads=1,
                chips=n,
                ram_mib=1024,
                seconds=30,
                argv=["true"],
                hbm_mib="whole",
            )
            for n in [1, 2]
        ],
    )
    apply_profiles(desc, dict(family="tide", timing="settle", n=2, width=64, cohort="C", graph={"nodes": 4}))
    s = Station(tmp_path, {}, monkeypatch, tasks=[desc])
    monkeypatch.setenv("RUNQ_AUTHORITY_HOME", str(tmp_path / "host"))
    monkeypatch.setenv("RUNQ_COORDINATED", "1")
    local = tmp_path / "local"
    local.mkdir()
    monkeypatch.setenv("RUNQ_HOME", str(local))
    with singleton(s.root):
        for gen, width, tier in [(1, 2, 0), (2, 1, 1)]:
            v = next(v for v in desc["variants"] if v["chips"] == width and v["memory_level"] == tier)
            s.grant = dict(variant=v["id"], parts=[dict(node="cpu", slots=[[i, i] for i in range(width)])])
            monkeypatch.setenv("RUNQ_PARTICIPANTS", json.dumps(s.grant["parts"]))
            monkeypatch.setenv("TIDE_EXECUTION", v["env"]["TIDE_EXECUTION"])
            result = s.launch("train", world=width, kill_after_save=(gen == 1))
            if gen == 1:
                assert result["step"] == 1
    assert result["steps"] == 8 and result["tokens"] == 64
    profile = check_execution(desc, result, v["id"], 2, 1)
    assert profile["mode"] == "reception"
    segments = result["resources"]["execution_segments"]
    assert [(s["world"], s["tokens"]) for s in segments] == [(2, 8), (1, 56)]
    assert segments[0]["key"][1] == 1 and segments[1]["key"][1] == 2
    for changes in (dict(start=1), dict(tokens=8), dict(world=2), dict(max_rows=50), dict(scaled_steps=1)):
        altered = deepcopy(result)
        altered["resources"]["execution_segments"][-1].update(changes)
        with pytest.raises(ValueError):
            check_execution(desc, altered, v["id"], 2, 1)


def test_one_rank_faults_do_not_advance_the_other_rank(tmp_path):
    from test_r4_train import dataset

    dataset(tmp_path / "data/fineweb")
    env = dict(os.environ, TORCH_DEVICE_BACKEND_AUTOLOAD="0")
    output = tmp_path / "steps"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            "--nproc-per-node=2",
            ROOT / "scripts/check_r5_retry.py",
            "--inputs",
            tmp_path,
            "--out",
            output,
            "--device",
            "cpu",
        ],
        cwd=ROOT,
        env=env,
        timeout=100,
        check=True,
    )
    results = [json.loads((output / f"retry-{rank}.json").read_bytes()) for rank in [0, 1]]
    assert results[0] == results[1]
    assert [r["updates"] for r in results[0]] == [1, 1, 1, 0]


def test_device_failure_evidence(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts/remote_site"))
    from rank import classify, device_failure

    msg = "TIDE_FAILURE_PHASE=backward\nRuntimeError: NPU out of memory. Tried to allocate 6.97 GiB"
    assert device_failure(msg) and classify(msg)[:2] == ("OOM", "backward")
    assert not device_failure("out of memory on host")
    assert classify("GradientRangeError: exhausted")[0] == "NUMERIC"
    assert classify("561103 aclnnEmbedding out of memory")[0] == "OPERATOR"


@pytest.mark.parametrize("old,new", [(2, 4), (2, 8), (4, 8), (8, 2)])
def test_mount_cross_width_hard_stop(tmp_path, monkeypatch, old, new):
    from runqlib.work_authority import singleton
    model = dict(family="transformer", d=16, heads=2, layers=1, ffn_width=24, window=8)
    c = small(model, id="train", study="R5", observe_mi=[32/2**20, 64/2**20],
              update_tokens=32, precision="fp32", mode="train", start_tokens=0,
              target_tokens=96, checkpoint_steps=1)
    station = Station(tmp_path, dict(train=c), monkeypatch)
    monkeypatch.setenv("RUNQ_AUTHORITY_HOME", str(tmp_path / "host"))
    monkeypatch.setenv("RUNQ_COORDINATED", "1")
    local = tmp_path / "local"
    local.mkdir()
    monkeypatch.setenv("RUNQ_HOME", str(local))
    with singleton(station.root):
        for width, crash in [(old, True), (new, False)]:
            parts = [dict(node="cpu", slots=[[i,i] for i in range(width)])]
            station.grant["parts"] = parts
            monkeypatch.setenv("RUNQ_PARTICIPANTS", json.dumps(parts))
            out = station.launch("train", world=width, kill_after_save=crash)
            if crash:
                assert out["step"] == 1
        assert out["steps"] == 3 and out["tokens"] == 96
        area = station.j.attempt(station.j.get("train"))
        progress = json.loads((area/"progress-r0.json").read_bytes())
        assert (progress["first_step"], progress["step"]) == (2, 3)
        note = json.loads((area/"metrics/milestones.json").read_bytes())
        assert note["curve"] == out["work"]["quality_curve"]
        assert [p["at"] for p in out["work"]["quality_curve"]] == [32, 64]
        assert out["checkpoint"]["generation"] == 2
