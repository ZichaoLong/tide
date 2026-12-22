"""Portable R5 controls, probe evidence and offline subsets. No device discovery."""

from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import time
import pytest

from pilotlab.r4_campaign import initial_tasks
from pilotlab.r5_models import baseline
from scripts import r4_decisions, r5_policy, r5_return
from scripts.remote_site import r5_groups, research_groups

ROOT = Path(__file__).resolve().parents[1]
PLAN = json.loads((ROOT / "docs/evidence/r5/research.json").read_bytes())
TASKS = {t["id"]: t for t in initial_tasks(PLAN)}


def site():
    snap = dict(
        batch=PLAN["batch"],
        baseline="base",
        site="here",
        implementation="i",
        final=False,
        plan=dict(revision=0, head=None, sealed=False),
        members={},
        policies=[],
        lineage=[],
        models={},
        tasks={},
        programs={},
        decisions={},
        sampled_at=1,
        gate=dict(through=None),
    )
    return r5_policy.projected(snap, [dict(add=list(TASKS.values()))])


def panel():
    a = baseline(128, 4, 2, 8, 1)
    del a["router_gate"]
    return dict(
        group="X",
        models=[dict(model_id="xa", spec=a), dict(model_id="xb", spec=baseline(128, 4))],
        seeds=[5012, 5011],
        priority=52,
        after=[next(iter(TASKS))],
        promote=dict(top=1, continue128=True),
    )


def test_probe_signal_and_real_dependencies(tmp_path, capsys):
    cards = dict(visible_chips=16, sampled_at=time.time(), counts={})
    pulse = dict(at=cards["sampled_at"], seq=3)

    def action(s):
        return research_groups.advice(s, pulse, cards, pulse["at"])

    states = {}

    def summary():
        return research_groups.probe_summary(TASKS, states, {})

    s = summary()
    assert s["total"] == 16 and s["probe"] == s["restored"] == s["ready"] == 0 and s["opened"] == []
    assert "等待" in action(s)
    r = next(t for t in TASKS.values() if t["metadata"]["r4"]["stage"] == "restore")
    p = r["after"][0]
    assert TASKS[p]["metadata"]["r4"]["case"]["target_tokens"] == 6144
    assert r["metadata"]["r4"]["case"]["target_tokens"] == 8192
    states[p] = dict(state="accepted")
    s = summary()
    assert s["probe"] == 1 and s["restored"] == 0 and s["ready"] == 0
    states[r["id"]] = dict(state="blocked")
    assert "errors" in action(summary())
    states[r["id"]] = dict(state="accepted")
    s = summary()
    assert s["opened"] == ["A"] and s["restored"] == 1 and s["ready"] > 0 and "扩容" in action(s)
    assert "过旧" in research_groups.advice(s, pulse, cards, pulse["at"] + 181)
    assert "未见" in research_groups.advice(s, pulse, dict(cards, visible_chips=0), pulse["at"])
    assert "errors" in research_groups.advice(s, pulse, dict(cards, counts={"blocked": 1}), pulse["at"])
    (tmp_path / "authority").mkdir()
    for path, body in [
        ("authority/status.json", pulse),
        ("coordinator-brief.json", cards),
        ("site-brief.json", dict(at=pulse["at"], revision=0, probes=s)),
    ]:
        (tmp_path / path).write_text(json.dumps(body))
    research_groups.display_probes(tmp_path, False)
    text = capsys.readouterr().out
    assert "恢复 1/16" in text and "通过示例" in text and "可按积压分批扩容" in text
    research_groups.display_probes(tmp_path, True)
    assert len(json.loads(capsys.readouterr().out)["rows"]) == 16


def test_change_sets_without_changing_original_or_queued_operations():
    snap = site()
    sets = {
        "heavy": [{"cohort": ["D", "E"], "stage": "exploration24"}],
        "watch": [{"cohort": "E", "stage": "exploration24"}, {"family": "moe", "cohort": "A"}],
        "future": [{"cohort": "X"}],
    }
    policy = r5_policy.build(PLAN, snap, "worksets", {}, embedded=sets)
    projected = r5_policy.projected(snap, policy["steps"])
    ids = r5_groups.members_for(projected, "heavy")
    assert len(ids) == 112
    watch = r5_groups.members_for(projected, "watch")
    assert len(watch & ids) == 64
    counts = research_groups.summarize(TASKS, {}, {}, sets)
    assert counts["heavy/*"]["total"] == 112 and counts["*/exploration24"]["total"] == 384
    assert counts["future/*"]["total"] == 0
    policy = r5_policy.build(PLAN, snap, "priority", {"cohort": ["heavy", "watch"]}, 45, previous=policy)
    assert set(policy["steps"][-1]["priorities"]) == ids | watch
    policy = r5_policy.build(
        PLAN, snap, "worksets", {}, embedded={"heavy": [{"cohort": "G"}], "watch": None}, previous=policy
    )
    assert set(policy["steps"][1]["priorities"]) == ids | watch
    projected = r5_policy.projected(snap, policy["steps"])
    assert r5_groups.members_for(projected, "heavy") == r5_groups.members_for(projected, "G")
    assert "watch" not in projected["worksets"]
    for bad in [{"E": [{"stage": "restore"}]}, {"x": [{}]}, {"x": [{"unknown": "Y"}]}, {"absent": None}]:
        with pytest.raises(ValueError):
            r5_policy.build(PLAN, snap, "worksets", {}, embedded=bad)


def test_append_and_select_paired_seeds():
    snap = site()
    first = r5_policy.build(PLAN, snap, "append", {}, embedded=panel())
    step = first["steps"][0]
    by_id = {t["id"]: t for t in step["add"]}
    rule = step["promotion"]
    assert len(by_id) == 8 and len(rule["inputs"]) == 4
    assert rule["rows"]["xa"]["embedded_spec"]["router_gate"] == "full-softmax-selected"
    with pytest.raises(ValueError):
        r5_policy.build(PLAN, snap, "append", {}, embedded=panel(), previous=first)
    with pytest.raises(ValueError):
        r5_policy.build(PLAN, snap, "worksets", {}, embedded={"X": [dict(stage="probe")]}, previous=first)
    policy = r5_policy.build(
        PLAN,
        snap,
        "worksets",
        {},
        embedded={"x24": [dict(cohort="X", stage="exploration24")]},
        previous=first,
    )
    for act in ("defer", "resume", "withdraw"):
        policy = r5_policy.build(PLAN, snap, act, {"cohort": ["x24"]}, previous=policy)
        assert sorted(policy["steps"][-1][act]) == rule["inputs"]
    evidence = {}
    for key in rule["inputs"]:
        c = by_id[key]["metadata"]["r4"]["case"]
        assert by_id[key]["priority"] == 52 and len(by_id[key]["after"]) == 2
        a = c["model_id"] == "xa"
        evidence[key] = dict(
            seed=c["seed"], coverage="same", lr=c["lr"], nll=1.5 if a else 2, a=90 if a else 50
        )

    def choose(strategy):
        return r4_decisions.promote(PLAN, dict(rule, criterion=strategy), by_id, evidence)

    _, members, _, children, _ = choose("mean_nll")
    assert members[0]["model"] == "xa" and evidence[members[0]["parent"]]["seed"] == 5011
    assert children[0]["after"] == [members[0]["parent"]] and children[1]["after"] == [children[0]["id"]]
    assert choose("mean_activity")[1][0]["model"] == "xb"
    # If a seed was withdrawn the remaining seed cannot win by itself.
    del evidence[members[0]["parent"]]
    assert choose("mean_nll")[1][0]["model"] == "xb"
    next(iter(evidence.values()))["coverage"] = "other"
    with pytest.raises(ValueError):
        choose("mean_nll")
    rule["rows"]["xa"]["model_sha256"] = "wrong"
    with pytest.raises(ValueError):
        r5_groups.validate_promotion(rule, step["add"])


@pytest.mark.parametrize("fail", ["reserved", "recipe", "window", "dupe", "dependency", "name", "gate"])
def test_append_guardrails(fail):
    item = panel()
    row = item["models"][0]
    if fail == "reserved":
        row["seeds"] = PLAN["formal_seeds"]
    if fail == "recipe":
        row["lr"] = 0.002
    if fail == "window":
        row["spec"]["window"] = 4096
    if fail == "dupe":
        row["model_id"] = item["models"][1]["model_id"]
    if fail == "dependency":
        item["after"] = ["missing"]
    if fail == "name":
        item["group"] = "A"
    if fail == "gate":
        row["spec"]["router_gate"] = "selected-softmax"
    with pytest.raises(ValueError):
        r5_policy.build(PLAN, site(), "append", {}, embedded=item)


def test_compact_slices_are_bounded_and_do_not_authorize_policy():
    body = site()
    body["worksets"] = {"pair": [{"cohort": ["D", "E"], "stage": "exploration24"}]}
    body["promotions"] = {}
    for m in body["members"].values():
        m.update(revision=1, generation=1, priority=1)
    with pytest.raises(ValueError):
        r5_return.gate(body, "pair", "exploration24")
    for k in r5_groups.members_for(body, "pair"):
        m = body["members"][k]
        m["state"] = "accepted"
        body["tasks"][k] = dict(program_revision=12, value=7)
        body["models"][m["case"]["model_id"]] = dict(sha="ok")
    body["programs"] = {"12": {}, "11": {}}
    r5_return.gate(body, "pair", "exploration24")
    pair = r5_return.subset(body, "pair")
    assert len(pair["tasks"]) == len(pair["members"]) == 112 and set(pair["programs"]) == {"12"}
    e = r5_return.subset(dict(body, sampled_at=2), "E")
    with pytest.raises(ValueError, match="全站"):
        r5_policy.build(PLAN, pair, "defer", {"cohort": ["E"]})
    for a, b in [(pair, e), (e, pair)]:
        merged = r5_return.combine(a, b)
        assert merged["partial"] and len(merged["tasks"]) == 112
        assert r5_return.combine(merged, dict(body, sampled_at=3)) == dict(body, sampled_at=3)
    conflict = deepcopy(e)
    next(iter(conflict["tasks"].values()))["value"] = 9
    with pytest.raises(ValueError, match="冲突"):
        r5_return.combine(pair, conflict)
    with pytest.raises(ValueError):
        r5_return.combine(pair, dict(e, site="other"))


def test_service_reused_path_uses_registered_batch(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("tide_service", ROOT / "scripts/tide-service.py")
    service = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(service)
    old, new = [f"tide-coordinator-{letter * 16}.service" for letter in ("a", "b")]
    monkeypatch.setattr(service, "units", lambda: [old, new])
    monkeypatch.setattr(service, "config", lambda unit: (tmp_path,))
    folder = tmp_path / "state/authority"
    folder.mkdir(parents=True)
    (folder / "host.json").write_text(json.dumps(dict(batch="b" * 32)))
    assert service.select(tmp_path) == new
    monkeypatch.setattr(service, "units", lambda: [old])
    with pytest.raises(ValueError):
        service.select(tmp_path)


def test_mixed_groups_refresh_controls_per_task():
    before = site()
    for m in before["members"].values():
        m.update(revision=0, generation=0, priority=1)
    after = deepcopy(before)
    after["plan"].update(revision=1, head="later")
    after["lineage"] = ["later"]
    for m in after["members"].values():
        m.update(priority=25)
    first = r5_return.subset(before, "A")
    second = r5_return.subset(after, "B")
    both = r5_return.combine(first, second)
    refreshed = r5_return.combine(both, r5_return.subset(after, "A"))
    assert {m["priority"] for m in refreshed["members"].values()} == {25}
    assert r5_return.combine(both, after) == after
