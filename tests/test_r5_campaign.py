"""Small independent oracles. All selection measurements below are synthetic."""

from collections import Counter
import copy
import json
from pathlib import Path
import pytest
import torch

from pilotlab.local_moe import MODES
from pilotlab.models3 import build_model
from pilotlab.r4_campaign import MI, digest, initial_tasks
from pilotlab.r5_campaign import decide
from pilotlab.r5_models import baseline
from pilotlab.r5_diagnostics import enable_attribution, active_categories
from scripts import r4_decisions as choices
from scripts import r5_return as packets
from scripts import r5_policy, r5_report
from scripts.remote_site.research_groups import summarize

BASE = Path(__file__).resolve().parents[1] / "docs/evidence/r5"
PLAN = json.loads((BASE / "research.json").read_bytes())
TASKS = initial_tasks(PLAN)


def test_frozen_plan():
    assert PLAN["batch"] == "tide-r5-" + digest({k: v for k, v in PLAN.items() if k != "batch"})[:12]
    specs = json.loads((BASE / "models.json").read_bytes())
    assert digest(specs) == PLAN["model_table_sha256"]
    assert len({digest(s) for s in specs.values()}) == len(specs) == 264
    assert {k: len(v) for k, v in PLAN["design"]["groups"].items()} == dict(
        A=48, B=24, C=24, D=24, E=64, F=24, G=24, H=32
    )
    assert Counter(t["metadata"]["r4"]["stage"] for t in TASKS) == dict(
        probe=16, restore=16, exploration24=384, tune4=96, batch96=16, bridge12=8
    )
    assert len(set(t["id"] for t in TASKS)) == 536
    assert len(choices.decision_names(PLAN)) == 26
    for desc in TASKS:
        case = desc["metadata"]["r4"]["case"]
        assert case["study"] == "R5" and case["target_tokens"] % case["update_tokens"] == 0
        assert all(v["chips"] * case["sequence_length"] <= case["update_tokens"] for v in desc["variants"])
        assert desc["allow_yield"] and desc["restart"] == "checkpoint"
    assert (
        384 * 24
        + 16 * 6 * 4
        + 32 * 20
        + 48 * 72
        + 48 * 32
        + 16 * 96
        + 8 * 288
        + 96 * 96
        + 12 * 288
        + 8 * 12
        == PLAN["limits"]["maximum_training_mi"]
    )


class Evidence:
    def __init__(self):
        self.by_id = {t["id"]: t for t in TASKS}
        self.wait = set()
        self.removed = set()

    def terminal(self, d):
        assert d["id"] in self.by_id
        return d["id"] not in self.wait

    def get(self, d):
        if d["id"] in self.removed:
            return None
        c = d["metadata"]["r4"]["case"]
        key = c["model_id"]
        row = PLAN["rows"][key]
        return dict(
            model=key,
            seed=c["seed"],
            task=d["id"],
            coverage=str(c["sequence_length"]),
            lr=c["lr"],
            p=row["backbone"],
            a=row["backbone"] * 0.75,
            ratio=0.75,
            nll=4 + abs(c["lr"] - 0.0003),
        )

    def run(self, key):
        return decide(PLAN, self, key, choices.ranked_recipes, choices.match_score)


def test_all_decisions_seed_integrity_and_isolation():
    ev = Evidence()
    generated = {}
    for key in choices.decision_names(PLAN):
        out = ev.run(key)
        assert out == ev.run(key)
        for t in out[3]:
            assert generated.setdefault(t["id"], t) == t
            meta = t["metadata"]["r4"]
            if meta["stage"] == "long96":
                assert meta["case"]["seed"] == 5011
                assert ev.by_id[t["after"][0]]["metadata"]["r4"]["stage"] == "exploration24"
            if meta["stage"] == "confirmation":
                assert (
                    len(t["after"]) == 1
                    and generated[t["after"][0]]["metadata"]["r4"]["stage"] == "formal96"
                )
                assert meta["case"]["evaluation_split"] == "confirmation"
    stages = Counter(t["metadata"]["r4"]["stage"] for t in generated.values())
    assert stages["long96"] == stages["continue128"] == 48
    assert stages["tune24"] == 32
    assert stages["confirmation"] == stages["formal96"] <= 96
    assert all(v["lr"] == 0.0003 for v in ev.run("tune-B")[1])
    assert len({m["model"] for m in ev.run("tune-B")[1]}) == 2
    assert all(PLAN["rows"][m["model"]]["window"] == 128 for m in ev.run("wild-H")[1])
    assert not ev.run("match-E")[4]["missing_roles"]
    ev.removed={t["id"] for t in TASKS if t["metadata"]["r4"]["cohort"]=="A"}
    assert ev.run("match-E")[4]["missing_roles"]==["dense_P","dense_A","moe_joint"]
    ev.removed.clear()
    parent = ev.run("panel-C")[2][0]["task"]
    ev.wait = {parent}
    assert ev.run("panel-C") is None and ev.run("panel-D") is not None
    ev.wait = set()
    ev.removed = {parent}
    assert len(ev.run("panel-C")[1]) == 3 and ev.run("panel-C")[4]["missing_roles"]


@pytest.mark.parametrize("mode", MODES)
def test_local_moe_activity_and_split(mode):
    torch.manual_seed(7)
    model = build_model(baseline(64, 3, 2, 16, 2, mode), 128)
    enable_attribution(model)
    x = torch.randint(0, 128, (2, 11))
    mask = x != x[0, 0]
    full = model(x, record_work=True, target_mask=mask)
    a = model(x[:, :4])
    b = model(x[:, 4:], a.state)
    torch.testing.assert_close(full.logits, torch.cat([a.logits, b.logits], 1), rtol=2e-5, atol=2e-6)
    assert all(
        sum(r["dispatch_rows_by_expert"]) == 2 * model.lanes * mask.sum() for r in full.work["routing"]
    )
    assert active_categories(model, full.work)["content"] > 0
    (full.logits.square().mean() + 0.01 * full.auxiliary_loss).backward()
    assert model.blocks[0].router.grad.abs().sum() > 0


def sample():
    t = next(t for t in TASKS if t["metadata"]["r4"]["stage"] == "batch96")
    m = t["metadata"]["r4"]
    member = dict(
        case=m["case"],
        group=m["cohort"],
        stage=m["stage"],
        state="accepted",
        generation=2,
        control="active",
        revision=7,
    )
    return dict(
        schema=packets.FORMAT,
        batch=PLAN["batch"],
        baseline="base",
        implementation="contract",
        site="site",
        lineage=["first"],
        members={t["id"]: member},
        policies=[],
        decisions={},
        models={},
        programs={},
        tasks={},
        final=False,
        plan=dict(revision=1, sealed=False),
    )


def test_return_conflicts_and_policy(tmp_path):
    data = sample()
    f = tmp_path / "result.json.gz"
    packets.write(f, data)
    result = packets.read(f)
    assert packets.combine(data, result) == data
    for change in (dict(lineage=["wrong"]), dict(members={}), dict(site="another")):
        with pytest.raises(ValueError):
            packets.combine(data, dict(data, **change))
    with pytest.raises(ValueError):
        packets.gate(data, None, "formal96")
    package = r5_policy.build(PLAN, data, "extend", dict(stage=["batch96"]))
    a, b = package["steps"][0]["add"]
    assert b["after"] == [a["id"]]
    assert b["metadata"]["r4"]["case"]["target_tokens"] == 384 * MI
    assert a["metadata"]["r4"]["case"]["start_tokens"] == 96 * MI
    data["policies"].append(digest(package["steps"][0]))
    with pytest.raises(ValueError):
        r5_policy.build(PLAN, data, "priority", dict(stage=["batch96"]), 11)
    assert (
        len(r5_policy.build(PLAN, data, "priority", dict(stage=["batch96"]), 11, previous=package)["steps"])
        == 2
    )
    first = next(iter(data["members"]))
    late = copy.deepcopy(data)
    late["members"][first]["generation"] -= 1
    with pytest.raises(ValueError):
        packets.combine(data, late)
    packets.write(tmp_path / "plain", data)
    corrupt = (tmp_path / "plain").read_bytes().replace(b"first", b"other")
    (tmp_path / "plain").write_bytes(corrupt)
    with pytest.raises(ValueError):
        packets.read(tmp_path / "plain")


def test_group_gate_and_missing_anchor():
    data = sample()
    data["decisions"] = {"match-E": dict(tasks=["primary", "control"])}
    done = dict(group="E", stage="confirmation", state="accepted", control="active")
    data["members"] = {
        "primary": done,
        "control": dict(done, group="A", state="running"),
        "unrelated": dict(done, group="A", state="pending"),
    }
    with pytest.raises(ValueError, match="1 项未接受"):
        packets.gate(data, "E", "confirmation")
    data["members"]["control"]["state"] = "accepted"
    packets.gate(data, "E", "confirmation")
    ids = PLAN["design"]["fixed_groups"]["panel-C"]
    data["decisions"] = {"panel-C": dict(
        status="incomplete", members=[dict(model=m, role="fixed") for m in ids[1:]],
        details=dict(missing_roles=[ids[0]]),
    )}
    panels = r5_report.tables(PLAN, data)["registered_panels"]
    assert len(panels) == 3
    assert all(p["primary"] == ids[0] and not p["registered_complete"] for p in panels)


def test_view_and_append():
    view = summarize({d["id"]: d for d in TASKS}, {}, {})
    assert view["*/probe"]["ready"] == 16 and view["*/restore"]["ready"] == 0
    assert view["C/exploration24"]["total"] == 48
    x = r5_policy.build(
        PLAN, sample(), "append", {}, embedded=dict(model_id="new-a", spec=baseline(128, 4))
    )
    chain = x["steps"][0]["add"]
    assert chain[-1]["after"] == [chain[1]["id"]]
    assert chain[-1]["metadata"]["r4"]["case"]["model"]["layers"] == 4
