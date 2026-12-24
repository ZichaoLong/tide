"""028 research additions, checkpoint fences, expert partitions and stateless returns."""

from collections import Counter
import copy
import json
from pathlib import Path

import pytest
import torch

from pilotlab.local_moe import repartition
from pilotlab.models3 import build_model
from pilotlab.r4_campaign import MI, digest
from pilotlab.r4_train_state import compatible_contract
from pilotlab.r5_models import baseline
from pilotlab.r5_sources import DEGREE, PARTITION, RECTANGULAR
from scripts import r5_appendix, r5_policy, r5_return
from scripts.remote_site.r5_groups import members_for, progress_board
from scripts.remote_site.result_contract import validate_contract

PLAN, MODELS = (json.loads((r5_appendix.FROZEN / name).read_bytes()) for name in ("research.json", "models.json"))


def snapshot():
    return dict(schema=r5_return.FORMAT, batch=PLAN["batch"], baseline="base", site="here",
                implementation="i", final=False, plan=dict(revision=0, head=None, sealed=False),
                members={}, policies=[], lineage=[], models={}, tasks={}, programs={}, decisions={},
                sampled_at=1, gate=dict(through=None))


def test_registered_tracks_have_exact_ancestors_and_no_repeats():
    old = snapshot()
    policy = r5_appendix.generate(PLAN, MODELS, old)
    step, = policy["steps"]
    assert set(step) == {"add", "worksets"}
    snap = r5_policy.projected(old, [step])
    tasks = {d["id"]: d for d in step["add"]}
    assert len(tasks) == len(step["add"]) == 200
    assert Counter(m["stage"] for m in snap["members"].values()) == dict(
        probe=35, restore=35, exploration24=106, long96=24)
    views = {k:members_for(snap, k) for k in step["worksets"]}
    assert {k:len(v) for k,v in views.items()} == dict(recipe=48, receive=48, route=16, follow=24)
    assert len(views["recipe"] & views["receive"]) == 6
    assert len(set.union(*views.values())) == 130
    tracks, continued, parents = set(), Counter(), {}
    for key, task in tasks.items():
        m = snap["members"][key]
        c = m["case"]
        assert validate_contract(task["metadata"]) == "science"
        assert {v["chips"] for v in task["variants"]} == {1,2,4,8}
        eq = task["metadata"]["result_equals"]
        assert digest(c["model"]) == eq["resources.model_sha256"]
        assert task["priority"] < 40 and m["line"] == "development"
        if m["stage"] == "probe":
            assert not task["after"] and c["target_tokens"] == 6144
            continue
        predecessor, = task["after"]
        previous = snap["members"][predecessor]
        p = previous["case"]
        assert p["model"] == c["model"]
        if m["stage"] == "restore":
            assert previous["stage"] == "probe" and c["parent_task"] == predecessor
            continue
        assert c["seed"] in (5051,5052) and c["update_tokens"] == 2048 and c["sequence_length"] == 128
        arm = c["sampling_arm"]
        assert eq["resources.training_stream"] == PLAN["design"]["sampling"]["arms"][arm]
        signature = digest(c["model"]), arm, c["lr"], c["seed"]
        if m["stage"] == "exploration24":
            assert previous["stage"] == "restore" and c["parent_task"] is None
            assert parents.setdefault(c["model_id"], predecessor) == predecessor
            assert signature not in tracks
            tracks.add(signature)
            assert eq["optimizer_steps"] == eq["segment_steps"] == 12288
            assert eq["work.document_batches.order_sha256"] == r5_appendix.SAMPLE24[arm]["order_sha256"]
        else:
            assert previous["stage"] == "exploration24" and c["parent_task"] == predecessor
            assert (c["start_tokens"], c["target_tokens"]) == (24*MI, 96*MI)
            assert eq["optimizer_steps"] == 49152 and eq["segment_steps"] == 36864
            assert eq["work.document_batches.order_sha256"] == PLAN["design"]["sampling"]["expected"][arm]["order_sha256"]
            assert arm == "mix1" and all(c[k] == p[k] for k in ("seed","sampling_arm","lr","data_seed"))
            continued[signature[:-1]] += 1
    assert len(continued) == 12 and set(continued.values()) == {2}
    assert len(parents) == 35 and len(tracks) == 106
    board, detail = progress_board(tasks, {}, {}, step["worksets"], {})
    assert board["J"]["total"] == 106 and board["follow"]["total"] == 24
    assert all(len(r) == 4 for r in detail["recipe"].values())
    assert len(detail["recipe"]) == 12
    with pytest.raises(ValueError):
        r5_appendix.generate(PLAN, MODELS, dict(old, policies=["another"]))
    with pytest.raises(ValueError):
        r5_appendix.generate(PLAN, MODELS, dict(old, partial=True))


def test_recipe_guards():
    candidate = dict(model_id="trial", spec=baseline(128, 4))
    for options in [[{}, {"sampling_arm":"sequential"}], [{"long96":1}], [{"sampling_arm":"typo"}],
                    [{"lr":-1}], [{"lr":float("inf")}]]:
        with pytest.raises(ValueError):
            r5_policy.append_group(PLAN, snapshot(), dict(group="test",models=[dict(candidate,recipes=options)]))


@pytest.mark.parametrize("experts", [16,64])
def test_distinct_balanced_vocabulary_groups_and_cache(experts):
    groups = experts//4
    a, b = [repartition(8192,groups,i) for i in range(2)]
    assert torch.equal(a, repartition(8192,groups,0))
    assert a.bincount().tolist() == [8192//groups]*groups
    assert len(b[a == 0].unique()) == groups
    assert len(a[::groups].unique()) == groups
    spec = baseline(32, 2, 2, experts, 1, "repartition")
    torch.manual_seed(42)
    model = build_model(spec, 128)
    torch.manual_seed(42)
    home = build_model(dict(spec, local="home"),128)
    assert model.state_dict().keys() == home.state_dict().keys()
    assert all(torch.equal(v, home.state_dict()[k]) for k,v in model.state_dict().items())
    tokens = torch.arange(24).reshape(3,8)
    full = model(tokens, record_work=True)
    prefix = model(tokens[:,:3])
    suffix = model(tokens[:,3:], state=prefix.state)
    torch.testing.assert_close(full.logits[:,3:], suffix.logits, atol=1e-5, rtol=1e-4)
    for rec in full.work["routing"]:
        assert rec["candidates"] == 4 and rec["selected"] == 1
        assert sum(rec["dispatch_rows_by_expert"]) == tokens.numel()
    full.logits.square().mean().backward()
    for block in model.blocks:
        assert torch.isfinite(block.router.grad).all() and block.router.grad.abs().sum() > 0


def test_restore_contract_unchanged_except_approved_source():
    current = dict(recipe={"lr":0.0003}, source=PARTITION, stream="same")
    for sha in (DEGREE, RECTANGULAR):
        old = dict(current, source=sha)
        assert compatible_contract(old,current) and not compatible_contract(current,old)
        assert not compatible_contract(old,dict(current,stream="changed"))


def test_incremental_roundtrip(tmp_path):
    old = snapshot()
    old.update(scheduling=dict(fleet=[["a"]], removed=1, special=1.0))
    new = dict(old, sampled_at=2, scheduling=dict(fleet=[["a"],["b"]], resize=[], special=1))
    new["members"] = {"x":dict(case={"x":0},generation=1,revision=1,state="pending")}
    new["tasks"] = {"retained":{"evidence":42}}
    patch = r5_return.difference(old,new)
    file = tmp_path / "diff.gz"
    r5_return.write(file,patch)
    assert r5_return.digest(r5_return.restore(old,r5_return.read(file,r5_return.DELTA))) == r5_return.digest(new)
    assert "removed" in old["scheduling"]
    assert patch["changes"]["scheduling"][1]["fleet"] == ["append",[["b"]]]
    with pytest.raises(ValueError):
        r5_return.restore(dict(old, sampled_at=0),patch)
    corrupt = copy.deepcopy(patch)
    corrupt["changes"].pop("tasks")
    with pytest.raises(ValueError):
        r5_return.restore(old,corrupt)
    for a,b in [(new,old),(old,dict(new,partial=True)),(old,dict(new,batch="elsewhere")),
                (new,dict(new,tasks={}))]:
        with pytest.raises(ValueError):
            r5_return.difference(a,b)


def test_interrupted_append_replays_once_without_per_member_journal_reads(tmp_path, monkeypatch):
    import sys
    from types import SimpleNamespace
    from scripts.remote_site import policy

    ledger = pytest.importorskip("runqlib.work_ledger")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts/remote_site"))
    # Instrument the actual ledger without requiring field status files or a live authority.
    monkeypatch.setitem(sys.modules, "field_status", SimpleNamespace(publish=lambda *args: None))
    state = tmp_path / "state"
    def work(key):
        return dict(id=key, metadata=dict(result_kind="execution"),
                    variants=[dict(id="cpu", backend="cpu", threads=1, ram_mib=256, argv=["true"])])
    ledger.Journal(state,dict(schema="runq.workload.v1", id="test", rolling=True, tasks=[work("original")]))
    (state/"site.json").write_text(json.dumps(dict(batch="test", base="base", site="here")))
    src = tmp_path/"append.json"
    package = policy.package_policy(dict(add=[work(f"task-{i}") for i in range(10)]),
                                    batch="test", baseline="base", site="here")
    src.write_text(json.dumps(package))
    calls = []
    real = ledger.Journal
    def opening(*args, **kwargs):
        calls.append(True)
        return real(*args, **kwargs)
    monkeypatch.setattr(ledger, "Journal", opening)
    def apply():
        calls.clear()
        report = policy.apply(tmp_path, state, src, dict(implementation="i"))
        assert len(calls) == 1
        return report
    first = apply()
    (state/"site-policy/1.json").unlink()
    assert first == apply() == apply()
    assert len(real(state).config["tasks"]) == 11
