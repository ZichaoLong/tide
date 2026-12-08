import csv
from pathlib import Path
import sys
from types import SimpleNamespace
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from r3_efs.assets import put, sha
from r3_efs.planning import forecast
from tide_calibration_plan import MI, SCREEN, FOLLOW, FORMAL


def test_live_forecast_uses_paired_site_rates_and_frozen_choice(tmp_path):
    rates = tmp_path / "planning-rates.json"
    put(rates, {"m": dict(backend="cpu", train_tps=100, eval_tps=500)})
    spec = dict(cases={}, tasks={}, original_batch=2, candidates=[[4, 2], [8, 4]])
    endpoints = {}
    for i, seed in enumerate((2026112001, 2026112002, 2026112011)):
        task = f"task{i}"
        spec["tasks"][task] = dict(seed=seed, sequence_length=128)
        for batch, ranks in [(2, 1), *spec["candidates"]]:
            case = f"s{i}-g{batch}r{ranks}"
            spec["cases"][case] = dict(task=task, kind="development" if i < 2 else "formal",
                                       target=FOLLOW if i < 2 else FORMAL, start=MI, eval_tokens=16384,
                                       batch=batch, ranks=ranks, threads=4, ram_mib=20480, hbm_mib=10240)
            if i < 2:
                endpoints[f"{case}@{SCREEN}"] = dict(efs_timing=True, rate=batch*100 + i*10)
    name = "seg/b/s0-g2r1@" + str(FOLLOW)
    study = SimpleNamespace(
        release=tmp_path, models={"m": dict(binding="b", family="tide")}, seen={}, representatives=set(),
        spec=lambda _: spec, manifest={"files": {rates.name: {"sha256": sha(rates)}}},
        decisions={}, blocked={}, review={}, native={}, confirmed={}, endpoints={"b": endpoints},
        products={("b", n): {"attempt": "accepted"} for n in endpoints},
        data=dict(deadline=None, source_deadline_unix=1, paused={}, native={"m": dict(task="old", backend="npu")}),
        policy={"m": dict(native_role="excluded_long", remaining_hours=15)},
        status=lambda _: dict(claimed={}, draining=False, final_published=False,
                              strategy=dict(mode="finish", fillers=True, prefer_models=[])),
        ready=lambda **_: [dict(name=name, model="m", limit=FOLLOW)], initial_resume=lambda *args: None,
    )
    live = forecast(study, None, [4], 1, "original", "necessary")
    assert live["still_to_run"]["follow"] == 6 and live["scenario"]["onsite_suffix_rates"] == 1
    assert live["deadline"] is None and "hours_to_deadline" not in live
    for limit in (2, 4):
        trial = []
        forecast(study, None, [4], 1, "largest", "necessary", rows_out=trial,
                 strategy={**live["strategy"], "max_candidate_ranks": limit})
        assert [r["ranks"] for r in trial if r["stage"] == "new_b" and r["scenario_selected"]] == [limit]
    assert "max_candidate_ranks" not in study.status(None)["strategy"]
    two, four = [], []
    for pair, table in [((4, 2), two), ((8, 4), four)]:
        what_if = forecast(study, None, [4], 1, "original", "necessary", rows_out=table, assumed_recipes={"m": pair})
        assert what_if["scenario"]["assumed_recipes"]["m"] == dict(requested=pair, effective=pair, frozen=False)
        assert [r["ranks"] for r in table if r["stage"] == "new_b" and r["scenario_selected"]] == [pair[1]]
    assert [r for r in two if r["stage"] in ("screen", "follow")] == [r for r in four if r["stage"] in ("screen", "follow")]
    with pytest.raises(ValueError, match="没有登记"):
        forecast(study, None, [4], 1, "original", "necessary", assumed_recipes={"m": (4, 1)})
    with pytest.raises(ValueError, match="已排除"):
        forecast(study, None, [4], 1, "original", "necessary", assumed_recipes={"m": (8, 4)},
                 strategy={**live["strategy"], "max_candidate_ranks": 2})
    study.decisions["b"] = dict(batch=2, ranks=1, calibration_endpoint=SCREEN)
    study.ready = lambda **_: []
    target = tmp_path / "tasks.csv"
    after = forecast(study, None, [4], 2, "largest", "all", target)
    assert after["still_to_run"].get("follow", 0) == 0
    with target.open() as stream:
        rows = list(csv.DictReader(stream))
    formals = {int(r["batch"]): r for r in rows if r["stage"] == "new_b"}
    assert {b: float(row["train_tps"]) for b, row in formals.items()} == {2: 200, 4: 400, 8: 800}
    assert formals[2]["scenario_selected"] == "1"
    assert formals[4]["state"] == formals[8]["state"] == "not_selected"
    assert all(r["state"] == "not_selected" for r in rows if r["stage"] == "follow")
    study.decisions["b"] = dict(batch=8, ranks=4, calibration_endpoint=SCREEN)
    frozen = forecast(study, None, [4], 1, "original", "necessary", assumed_recipes={"m": (4, 2)})
    assert frozen["scenario"]["assumed_recipes"]["m"] == dict(requested=(4, 2), effective=(8, 4), frozen=True)
    locked = []
    study.rolling_confirmations = True
    forecast(study, None, [4], 1, "largest", "necessary", rows_out=locked, strategy={**live["strategy"], "max_candidate_ranks": 2})
    formal, = [r for r in locked if r["stage"] == "new_b" and r["scenario_selected"]]
    assert formal["ranks"] == 4
    assert next(r["dependency"] for r in locked if r["stage"] == "confirmation") == formal["task"]
    assert next(r["dependency"] for r in rows if r["stage"] == "confirmation") == "cohort/all-formals"


def test_status_counts_fresh_instances_individually_and_allows_missing_observations():
    from tide_efs import parse_assumed_recipe, parse_instance_group, target_capacity
    import argparse

    assert parse_instance_group("1x100") == (1, 100) and parse_instance_group("4") == (4, 1)
    assert parse_assumed_recipe("m-a=64/4") == ("m-a", (64, 4))
    with pytest.raises(argparse.ArgumentTypeError):
        parse_assumed_recipe("m-a=0/4")
    for bad in ("0", "2x0", "-1", "2,4"):
        with pytest.raises(argparse.ArgumentTypeError):
            parse_instance_group(bad)
    base = dict(backend="target-npu", state="running", healthy_chips=1, at=990, last_heartbeat=994)
    sessions = {str(i): dict(base) for i in range(4)}
    sessions.update(old=dict(base, healthy_chips=8, last_heartbeat=500),
                    closed=dict(base, healthy_chips=8, state="stopped"),
                    leaving=dict(base, healthy_chips=8, drain_requested=True))
    ready = [dict(backend="npu", world=n, name=str(n)) for n in (1, 2, 4)]
    obs = target_capacity(sessions, ready, {"1"}, 1000, 120)
    assert obs["total_observed_healthy_chips"] == 4 and obs["widest_observed_instance"] == 1
    assert obs["unobserved_instances"] == 1 and obs["ready_beyond_observed_width_by_ranks"] == {2: 1, 4: 1}
    sessions["wider"] = dict(base, healthy_chips=4)
    assert target_capacity(sessions, ready, set(), 1000, 120)["ready_beyond_observed_width_by_ranks"] == {}
    assert target_capacity({}, ready, set(), 1000, 120)["ready_beyond_observed_width_by_ranks"] is None
