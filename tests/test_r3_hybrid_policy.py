from collections import Counter, defaultdict
from copy import deepcopy
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from r3_efs.dispatch import offer
from r3_efs.policy import CPU, NPU, DEFAULT, Policy, validate
from r3_efs.simulation import jobs_for, replay


def policy():
    p = Policy.__new__(Policy)
    p.config = deepcopy(DEFAULT)
    p.config["sites"][CPU]["thread_budget"] = 16
    p.config["sites"][NPU]["default_threads"] = 1
    p.revision = "p"
    p.profiles = {
        "models": {
            "m": {
                "batch": 2,
                "threads": {
                    "4": {"train_tps": 1, "eval_tps": 1, "qualified": True},
                    "16": {"train_tps": 2, "eval_tps": 2, "qualified": True},
                },
            }
        }
    }
    p.rates = {"m": {"train_tps": 1, "eval_tps": 1, "backend": "cpu"}}
    p.critical = Counter(m=1)
    p.matched = defaultdict(set)
    p.mode = "finish"
    return p


def row(name, stage="new_b", world=1):
    return dict(
        model="m",
        task=name,
        stage=stage,
        state="waiting",
        scope="required",
        batch=2,
        ranks=world,
        remaining_train_tokens=3600,
        eval_tokens=0,
        hours=1,
        rate_basis="A3_cpu",
        ram_mib_per_rank=50,
        hbm_mib_per_rank=100,
        threads_per_rank=4,
        dependency="",
        scenario_selected=1,
    )


def test_width_semantics_priority_and_checkpoint():
    p = policy()
    r = row("task")
    assert p.resolve(r, CPU, 1)["threads"] == 16
    assert p.resolve(r, CPU, 8)["threads"] == 4
    local = p.config["sites"][CPU]
    local.update(threads_by_task={"task": 13}, threads_by_model={"m": 6}, threads_by_stage={"new_b": 8})
    assert validate(p.config, {"m"}, {"task"})
    assert p.resolve(r, CPU, 1)["threads"] == 13
    parent = dict(threads=7, backend="cpu", binding="b", batch=2, runtime={"python": "test"})
    assert p.resolve(r, CPU, 1, saved=parent)["threads"] == 7
    local["allow_thread_change"] = True
    assert "unqualified" in p.resolve(r, CPU, 1, saved=parent)["thread_source"]
    p.profiles.update(
        schema="tide-r3-cpu-profiles/v1", runtime=parent["runtime"], comparison={"reference_threads": 4}
    )
    p.profiles["models"]["m"]["binding"] = "b"
    local["threads_by_task"]["task"] = 16
    parent["threads"] = 4
    assert p.resolve(r, CPU, 1, saved=parent)["threads"] == 16
    assert p.resolve({**r, "batch": 8}, CPU, 1, saved=parent)["threads"] == 4
    assert p.resolve(r, NPU, 1, saved=parent)["threads"] == 4
    local["threads_by_task"]["task"] = 160
    assert p.resolve(r, CPU, 1)["threads"] == 160
    w = {"backend": "cpu", "world": 1, "hbm_mib": 0, **p.resolve(r, CPU)}
    report = {"capacity": {"threads": 320, "memory_headroom": 2**40}, "cards": {}}
    assert offer(w, report, {}, local)[1] == "site_thread_capacity"
    local["thread_budget"] = 160
    assert offer(w, report, {}, local) == (["cpu"], "ready")
    local["threads_by_task"]["task"] = 0
    with pytest.raises(ValueError):
        validate(p.config, {"m"}, {"task"})


def test_shapes_exclusive_seal_and_release_of_capacity():
    p = policy()
    rows = [row("screen", "screen", 2), row("formal"), row("confirm", "confirmation")]
    both = jobs_for(rows, {"m": CPU}, p, True)
    p.config["forecast"]["instance_chips"] = [1]
    result = replay(both, p, 2, True, 1.0)
    assert result["unfinished"] == 5 and result["days"] is None
    assert result["ready_beyond_instance_width_by_ranks"] == {2: 1}
    assert result["remaining_tasks_by_stage"] == {"screen": 1, "new_b": 1, "confirmation": 1}
    p.config["forecast"]["instance_chips"] = [2]
    p.config["forecast"]["exchange_hours"] = 2
    result = replay(both, p, 2, False, 1.0)
    assert result["unfinished"] == 0 and result["last_dependency_chain"] == [
        "screen",
        "formal",
        "cohort/all-formals",
        "confirm",
        "cohort/all-confirmations",
    ]
    assert result["days"] * 24 >= 7  # includes the round-trip to seal and return for CPU confirmation
    p.config["forecast"]["capacity_events"] = [{"hour": 3, "chips": 2}]
    assert replay(both, p, 0, False, 1.0)["days"] > result["days"]


def test_mixed_instances_do_not_need_a_dedicated_single_card_job():
    p = policy()
    rows = [row("prefix", "prefix"), row("screen", "screen", 4), row("formal"), row("confirm", "confirmation")]
    work = jobs_for(rows, {"m": NPU}, p, False)
    for layout in ([1, 1, 2, 4], [4, 4]):
        p.config["forecast"]["instance_chips"] = layout
        result = replay(work, p, 8, True, 1.0)
        assert result["unfinished"] == 0 and result["completed_tasks_by_stage"]["confirmation"] == 1
    p.config["forecast"]["instance_chips"] = [1, 1, 2]
    result = replay(work, p, 8, True, 1.0)
    assert result["days"] is None and result["completed_tasks_by_stage"] == {"prefix": 1}
    assert result["ready_beyond_instance_width_by_ranks"] == {4: 1}


def test_rolling_confirmation_can_finish_while_another_formal_waits_for_two_chips():
    p = policy()
    p.config["forecast"]["instance_chips"] = [1]
    ready = {**row("held/finished", "confirmation"), "model": "finished", "dependency": "formal/finished"}
    pending = row("formal/last", "new_b", 2)
    last = {**row("held/last", "confirmation"), "dependency": pending["task"]}
    owners = {"m": NPU, "finished": NPU}
    p.rates["finished"] = p.rates["m"]
    work = jobs_for([ready, pending, last], owners, p, False)
    assert work[ready["task"]]["deps"] == set() and work[last["task"]]["deps"] == {pending["task"]}
    result = replay(work, p, 1, False, 1.0)
    assert result["completed_tasks_by_stage"] == {"confirmation": 1} and result["days"] is None


def test_tracking_a_formal_endpoint_preserves_the_schedule_and_handles_missing_width():
    from r3_efs.simulation import scenarios

    p = policy()
    rows = [row("pair", "screen", 2), row("formal"), row("held", "confirmation")]
    owners = {"m": NPU}
    for width in (1, 2):
        p.config["forecast"]["instance_chips"] = [width]
        args = (rows, owners, p, [2])
        center = scenarios(*args, interval=False, track_models=["m"])["npu+sharing"]["2"]
        end = center.pop("tracked_formals")["m"]
        assert center == scenarios(*args, interval=False)["npu+sharing"]["2"]
        assert end["task"] == "formal" and end["ranks"] == 1
        if width == 1:
            assert end["days"] is None
        else:
            assert 0 < end["days"] < center["days"]
    rows[1]["state"] = "accepted"
    assert scenarios(*args, interval=False, track_models=["m"])["npu"]["2"]["tracked_formals"]["m"]["days"] == 0


def test_queue_sharing_measures_same_work_and_counts_each_chip_once():
    p = policy()
    p.config["forecast"]["shared_slowdown"] = 1.5
    rows = [row("a", "prefix"), row("b", "prefix")]
    work = jobs_for(rows, {"m": NPU}, p, False)
    assert replay(work, p, 1, False, 1.0)["busy_chip_hours"] == 2
    assert replay(work, p, 1, True, 1.0)["busy_chip_hours"] == 1.5
    critical = jobs_for([row("a", "screen"), row("b", "screen")], {"m": NPU}, p, False)
    assert replay(critical, p, 1, True, 1.0)["busy_chip_hours"] == 2


def test_exclusive_trials_and_watched_seed_cost_only_when_idle():
    p = policy()
    rows = [row("seed0", "screen"), row("seed1", "screen"), row("formal")]
    key = ("m", "binding", 2, 1, "training")
    probe = dict(key=key, guarded=False, predecessor=None, qualified=False, peak=0, shared_oom=False, manual=0)
    p.forecast_probes = dict.fromkeys(("seed0", "seed1"), probe)
    def run(chips, serial=False):
        work = jobs_for(rows, {"m": NPU}, p, False)
        return replay(work, p, chips, True, 1, tracked_formals=[rows[-1]], serialize_probes=serial)
    single = run(1, True)
    assert single["probe_idle_chip_hours_lower_bound"] == 0
    before, after = run(2, True), run(2)
    assert before["probe_idle_chip_hours_lower_bound"] == 1
    assert after["probe_idle_chip_hours_lower_bound"] == 0
    assert before["tracked_formals"]["m"]["days"] > after["tracked_formals"]["m"]["days"]
    p.forecast_probes["seed1"] = {**probe, "guarded": True, "predecessor": "seed0"}
    p.forecast_probes["seed0"] = {**probe, "guarded": True}
    assert run(2)["days"] == before["days"]
