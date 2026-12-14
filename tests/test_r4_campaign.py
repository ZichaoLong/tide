"""Research declaration and decision-frontier tests. Simulated NLLs are test fixtures."""

from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

import pytest
from pilotlab.r4_campaign import MI, digest, initial_tasks, task, following
from pilotlab.r4_resources import calibrate, observations
from scripts import r4_decisions as decisions

ROOT = Path(__file__).resolve().parents[1]
PLAN = json.loads((ROOT / "docs/evidence/r4/research.json").read_bytes())


def test_frozen_plan_budget_and_identity():
    p = PLAN
    tasks = initial_tasks(p)
    design = p["design"]
    shuffled = dict(p, design=dict(design, bins=dict(reversed(list(design["bins"].items())))))
    assert tasks == initial_tasks(shuffled)
    counts = Counter(t["metadata"]["r4"]["stage"] for t in tasks)
    assert counts == {
        "probe": 6,
        "restore": 6,
        "exploration24": 706,
        "tune4": 288,
        "batch12": 48,
        "batch48": 48,
        "bridge12": 12,
    }
    assert len({t["id"] for t in tasks}) == len(tasks) == 1114
    assert p["model_table_sha256"] == digest(json.loads((ROOT / "docs/evidence/r4/models.json").read_bytes()))
    assert Counter((r["family"], r["source"]) for r in p["rows"].values()) == {
        ("tide", "R3"): 344,
        ("tide", "new-tide"): 128,
        ("transformer", "R3"): 30,
        ("moe", "R3"): 92,
        ("transformer", "new-dense"): 48,
        ("moe", "new-moe"): 64,
    }
    assert len(design["bins"]) == 12 and all(len(models) == 4 for models in design["bins"].values())
    assert len(set(design["crossover"])) == len(set(design["bridge"])) == 12
    fixed = {m for group in design["fixed_groups"].values() for m in group}
    dynamic = [m for group in design["development_pools"] for m in group]
    assert not (fixed & set(dynamic)) and len(dynamic) == len(set(dynamic))
    assert len(design["core"]) == 8 and len(decisions.decision_names(p)) == 36
    assert (
        706 * 24 + 288 * 4 + 48 * (24 - 4) + 48 * 48 + 12 * 12 + 24 * 4 * 128 + 8 * 4 * 3 * 128
        == p["limits"]["max_research_loss_tokens"] / MI
        == 46080
    )
    for d in tasks:
        c = d["metadata"]["r4"]["case"]
        assert d["metadata"]["result_equals"]["plan_sha256"] == digest(c)
        assert c["target_tokens"] % c["update_tokens"] == 0
        assert all(
            v["threads"] == 2 and v["ram_mib"] == 6144 and v["hbm_mib"] == "whole" for v in d["variants"]
        )
        assert (
            d["family"] == c["model_id"]
            and d["scope"]["segment_tokens"] == c["target_tokens"] - c["start_tokens"]
        )


class SyntheticEvidence:
    def __init__(self):
        self.by_model = {}
        self.by_id = {}
        self.by_stage = defaultdict(list)
        self.controls = {}
        self.pending = set()
        for d in initial_tasks(PLAN):
            self.add(d)

    def add(self, d):
        k = d["id"]
        r = d["metadata"]["r4"]
        self.by_stage[r["stage"]].append(d)
        self.by_id[k] = d
        self.controls[k] = {"status": "active"}
        if r["stage"] == "exploration24":
            self.by_model[r["model_id"]] = d

    def terminal(self, d):
        return d["id"] not in self.pending

    def get(self, d):
        if not self.terminal(d) or self.controls[d["id"]]["status"] == "withdrawn":
            return None
        r = d["metadata"]["r4"]
        c = r["case"]
        row = PLAN["rows"][c["model_id"]]
        p = row["backbone"]
        a = row.get("structural_active") or p * 0.5
        return dict(
            model=c["model_id"],
            lr=c["lr"],
            seed=c["seed"],
            coverage="fixed-selection-coverage",
            task=d["id"],
            generation=1,
            nll=int(digest([c["model_id"], c["lr"]])[:8], 16) / 2**32,
            p=p,
            a=a,
            ratio=a / p,
        )


def test_dynamic_groups_development_only_and_dedup():
    ev = SyntheticEvidence()
    done = {}
    tasks = {}
    p = PLAN
    for b in p["design"]["bins"]:
        key = "tune-" + b
        kind, members, records, d, details = out = decisions.decide_tuning(p, ev, b)
        assert len(d) == 4 and len(members) == 2 and len(records) == 24
        done[key] = decisions.decision_record(key, "tune24", out)
        for t in d:
            ev.add(t)
    member_uses = 0
    for key, stage in decisions.decision_names(p).items():
        if stage == "tune24":
            continue
        result = decisions.decide_group(p, ev, done, key)
        receipt = decisions.decision_record(key, stage, result)
        assert len(receipt["members"]) <= 4 and set(
            v["seed"] for v in receipt["evidence"].values()
        ).isdisjoint(p["formal_seeds"])
        member_uses += len(result[3])
        tasks.update((d["id"], d) for d in result[3])
        done[key] = receipt
        if key.startswith("best-"):
            assert {m["role"] for m in receipt["members"]} == {"tide", "transformer", "moe"}
    assert 0 < len(tasks) <= member_uses and len(done) == 36
    for d in tasks.values():
        c = d["metadata"]["r4"]["case"]
        if c["mode"] == "eval":
            par = tasks[c["parent_task"]]["metadata"]["r4"]["case"]
            assert c["start_tokens"] == c["target_tokens"] == par["target_tokens"]
            assert c["evaluation_split"] == "confirmation"
        if c["seed"] in p["formal_seeds"] and c["start_tokens"] == 0:
            assert not c["parent_task"]


def test_missing_withdrawn_and_unfinished_never_become_wins():
    ev = SyntheticEvidence()
    key = "anchor-1"
    model = PLAN["design"]["fixed_groups"][key][0]
    desc = ev.by_model[model]
    ev.pending.add(desc["id"])
    assert decisions.decide_group(PLAN, ev, {}, key) is None
    ev.pending.clear()
    ev.controls[desc["id"]]["status"] = "withdrawn"
    r = decisions.decision_record(key, "long96", decisions.decide_group(PLAN, ev, {}, key))
    assert (
        r["status"] == "incomplete"
        and not r["tasks"]
        and r["details"]["missing_roles"] == ["tide", "dense_P", "dense_A", "moe_joint"]
    )
    b = next(iter(PLAN["design"]["bins"]))
    one = next(
        d for d in ev.by_stage["tune4"] if d["metadata"]["r4"]["model_id"] in PLAN["design"]["bins"][b]
    )
    ev.pending.add(one["id"])
    assert decisions.decide_tuning(PLAN, ev, b) is None
    assert (
        decisions.match_score(
            dict(p=100, a=30, ratio=0.3), dict(p=100, a=40, ratio=0.4), "moe_joint", PLAN["matching"]
        )
        is None
    )


def test_eligible_field_readings_control_sharing_and_duration():
    m = next(iter(PLAN["rows"]))
    t = task(PLAN, "exploration24", m)
    c = t["metadata"]["r4"]["case"]
    n = c["target_tokens"]
    usage = dict(
        backend="npu",
        world=1,
        ranks=[dict(hbm=dict(reserved_mib=4800), eval_seconds=5)],
        effective_train_tokens=n,
        train_seconds=40,
    )
    sample = dict(
        phase="execution",
        coverage="complete",
        process_table_observed=True,
        peers=0,
        sampled_peak_mib=5000,
        labels=dict(chip_model="910B", chip_capacity_mib="64000"),
    )
    state = {"observations": [sample]}
    first = observations(t, state, dict(resources=usage))
    assert first["bound_mib"] == 7274
    assert observations(t, state, dict(resources=dict(usage, microbatch_rows_per_rank=2))) is None
    for k, v in [("coverage", "mixed_environment"), ("peers", 1), ("process_table_observed", False)]:
        assert observations(t, {"observations": [dict(sample, **{k: v})]}, dict(resources=usage)) is None
    assert not any(v.get("max_workers") == 2 for v in calibrate(t, [first, first])["variants"])
    more = following(PLAN, t, "long96")
    new = calibrate(more, [first, dict(first, source="other-accepted")])
    assert any(v.get("max_workers") == 2 and v["labels"]["chip_model"] == "910B" for v in new["variants"])
    assert all(v.get("max_workers", 1) == 1 for v in t["variants"])


def test_cost_estimator_reports_covered_width_and_unobserved_work():
    from scripts.r4_time import estimate

    t = task(PLAN, "exploration24", next(iter(PLAN["rows"])))
    follow = following(PLAN, t, "long96")
    other = task(PLAN, "exploration24", next(iter(sorted(PLAN["rows"], reverse=True))))

    def member(d, state):
        return dict(contract=dict(r4=d["metadata"]["r4"], variants={"one": 1}), control="active", state=state)

    r = dict(
        schema="tide.site.snapshot.v1",
        batch=PLAN["batch"],
        plan={"revision": 1},
        members={
            t["id"]: member(t, "accepted"),
            follow["id"]: member(follow, "pending"),
            other["id"]: member(other, "pending"),
        },
        tasks={
            t["id"]: dict(
                generation=1,
                ranks=1,
                wall_seconds=370,
                fields=dict(resources=dict(backend="npu", train_seconds=300, ranks=[{"eval_seconds": 20}])),
            )
        },
    )
    r["sha256"] = digest(r)
    estimate4 = estimate(r, 4, [1, 2, 4])
    assert estimate4["covered"] == 1 and estimate4["missing"] == 1
    assert estimate4["idealized_covered_hours"] == pytest.approx((3 * 300 + 70) / 3600)
    assert estimate(r, 8, [8])["covered"] == 0
    r["plan"]["revision"] = 2
    with pytest.raises(ValueError):
        estimate(r, 4, [1])


def test_rank_receipt_cannot_fabricate_complete_decision_or_use_confirmation():
    with pytest.raises(ValueError, match="pending scientific decisions"):
        decisions.validate_return(
            PLAN, dict(batch=PLAN["batch"], members={}, tasks={}, decisions={}, final=True)
        )
    missing = decisions.decision_record(
        "anchor-1", "long96", ("strict_pair", [], [], [], {"missing_roles": ["tide"]})
    )
    missing["evidence"]["made-up"] = {"generation": 1}
    with pytest.raises(ValueError, match="unaccepted or ineligible"):
        decisions.validate_return(
            PLAN, dict(batch=PLAN["batch"], members={}, tasks={}, decisions={"anchor-1.json": missing})
        )


def test_scientific_publication_recovery_after_competing_plan(tmp_path, monkeypatch):
    import shutil

    runq = shutil.which("runq")
    if not runq:
        pytest.skip("offline runq runtime needed for the journal integration")
    monkeypatch.syspath_prepend(str(Path(runq).resolve().parent))
    from runqlib.work_ledger import Journal
    from runqlib.shared_io import atomic_json

    j = Journal(tmp_path / "state", dict(id="decisions", rolling=True, schema="runq.workload.v1", tasks=[]))
    addition = dict(
        id="follow", variants=[dict(id="cpu", backend="cpu", argv=["true"], threads=1, ram_mib=40)]
    )
    change = dict(id="science", base=0, add=[addition])
    j.revise(change)
    j.revise(dict(id="manual", base=1, priorities={"follow": 77}))
    path = j.path / "r4-publishing/intent.json"
    dest = j.path / "r4-decisions"
    record = dict(key="anchor-1", tasks=["follow"], evidence={"selection": "accepted g1"})
    atomic_json(path, dict(base=0, changes=change, outputs=[record]))
    assert decisions.replay_intent(j, path, dest) == 1
    assert j.plan()["revision"] == 2 and j.plan()["controls"]["follow"]["priority"] == 77
    assert json.loads((dest / "anchor-1.json").read_bytes()) == record and not path.exists()
    stale = dict(id="unpublished", base=1, withdraw=["follow"])
    atomic_json(path, dict(base=1, changes=stale, outputs=[dict(key="other")]))
    assert decisions.replay_intent(j, path, dest) == 0 and not (dest / "other.json").exists()


def test_prepared_decision_cannot_cross_operator_revision(tmp_path, monkeypatch):
    import shutil
    executable = shutil.which("runq")
    if not executable:
        pytest.skip("offline runq runtime needed for the journal integration")
    monkeypatch.syspath_prepend(str(Path(executable).resolve().parent))
    from runqlib.work_ledger import Journal
    state = tmp_path / "state"
    j = Journal(state, dict(id="frontier", rolling=True, schema="runq.workload.v1", tasks=[]))
    proposal = dict(base=0, changes=None, outputs=[dict(key="anchor-1", tasks=[], evidence={})])
    j.revise(dict(id="operator", base=0, add=[dict(id="new", variants=[
        dict(id="cpu", backend="cpu", threads=1, ram_mib=1, argv=["true"])])]))
    assert decisions.commit_advance(tmp_path, state, tmp_path, proposal) == 0
    assert not (state / "r4-decisions/anchor-1.json").exists()
    assert decisions.commit_advance(tmp_path, state, tmp_path, dict(proposal, base=1)) == 1
    assert (state / "r4-decisions/anchor-1.json").exists()
