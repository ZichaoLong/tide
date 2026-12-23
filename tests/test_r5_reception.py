"""021 receiver layout, source fences, observation and single-item recovery."""
from contextlib import nullcontext
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import time

import pytest
import torch

from pilotlab.r4_campaign import task
from pilotlab.r4_train_state import compatible_contract
from pilotlab.r4_train_work import EdgeTraffic
from pilotlab.r5_diagnostics import intervention
from pilotlab.r5_sources import BATCH, RECTANGULAR, DEGREE, checked_source
from scripts.check_r5_reception import audit
from scripts.remote_site.r5_telemetry import attempt_history, display_history
from scripts.remote_site.retry_reasons import repair_reception
from tide import ModelConfig, TopologyConfig, TideModel

ROOT = Path(__file__).resolve().parents[1]
FROZEN = ROOT / "docs/evidence/r5"
PLAN = json.loads((FROZEN / "research.json").read_bytes())
MODEL = "E-d256-n64-two-timed"


def test_reception_inventory():
    report = audit(FROZEN)
    assert report["batch"] == BATCH and report["models"] == 264
    by_id = {r["model"]:r for r in report["changed"]}
    assert set(by_id) == {f"E-d{d}-n{n}-two-{clock}" for d in (128, 256)
                          for n in (32, 64) for clock in ("timed","settle")}
    row = by_id[MODEL]
    assert (row["max_original"], row["max_selected"]) == (4422, 384)
    assert row["selected"] <= row["by_role"] < row["original"]
    assert row["bytes_per_slot_per_row"] == 128 * 6 * 256 * 4


def test_source_upgrade_is_one_way_and_only_for_identical_recipe():
    old = dict(source=RECTANGULAR, recipe=dict(lr=.001, batch=16), corpus="same")
    new = dict(old,source=DEGREE)
    assert compatible_contract(old,new)
    assert compatible_contract(new,new)
    assert not compatible_contract(new,old)
    assert not compatible_contract(dict(old,source="other"),new)
    assert not compatible_contract(dict(old,corpus="changed"),new)
    assert not compatible_contract(old,dict(new,recipe=dict(lr=.002,batch=16)))
    with pytest.raises(ValueError):
        checked_source(dict(batch=BATCH,revision=21,files={}))


@pytest.mark.parametrize("clock", ["timed", "settle"])
@pytest.mark.parametrize("dtype", [torch.float32,torch.float64])
@torch.no_grad()
def test_measure_and_intervene_on_original_edges(clock,dtype):
    torch.manual_seed(55)
    config = ModelConfig(topology=TopologyConfig(kind="multiscale", profile="compact-5-dd4",
        n=32,hubs=2,partition="mixed",timing=clock,period=6 if clock=="timed" else None),
        d=64,memory="X",sharing="region_shared",budget=2,attention_backend="math")
    plain = TideModel(config).eval().to(dtype)
    packed = TideModel(replace(config,reception_layout="degree")).eval().to(dtype)
    packed.load_state_dict(plain.state_dict())
    assert packed._row_groups
    x = torch.randn(1,4,64,dtype=dtype)
    for mode in (None, "mute_hub", "mute_dd"):
        observations = []
        for core in (plain, packed):
            meter = EdgeTraffic(core)
            mask = torch.tensor([[True,False,True,True]])
            with meter.measured(mask), (intervention(core, mode) if mode else nullcontext()):
                result = core(x, record_work=True)
                observations.append((result.readout(), result.work, meter.snapshot()))
        (a,wa,ta),(b,wb,tb) = observations
        torch.testing.assert_close((a,wa),(b,wb),rtol=2e-5,atol=2e-6)
        assert ta["covered"] and tb["covered"] and ta["structure"] == tb["structure"]
        assert ta["bins"].keys() == tb["bins"].keys()
        for key, stats in ta["bins"].items():
            for kind, value in stats.items():
                actual = tb["bins"][key][kind]
                if kind == "mass":
                    assert actual == pytest.approx(value, rel=2e-5, abs=1e-6)
                else:
                    assert actual == value


def test_repair_exact_old_generation_and_resume(tmp_path,monkeypatch,capsys):
    from runqlib.work_ledger import Journal
    from runqlib.shared_io import atomic_json
    monkeypatch.syspath_prepend(str(ROOT/"scripts/remote_site"))
    t = task(PLAN, "exploration24", MODEL, seed=5011)
    key = t["id"]
    assert hashlib.sha256(key.encode()).hexdigest().startswith("440345ce2c1a")
    j = Journal(tmp_path/"work",dict(schema="runq.workload.v1",id=BATCH,rolling=True,tasks=[dict(t,after=[])]))
    def grant(tier,revision):
        return dict(parts=[dict(node="instance",slots=[[0,0]],labels=dict(
                        chip_model="910B1",chip_capacity_mib="65536",release_picker="1",program=str(revision)))],
                    variant=next(v["id"] for v in t["variants"] if v["chips"]==1 and v["memory_level"]==tier))
    program = dict(batch=BATCH,revision=21,kind="program",base="base",implementation="x",
                   runq="c"*40,coordination="mount")
    first = j.claim(j.get(key),"instance",grant(1,18))
    assert j.start_group(first)
    area = j.attempt(first)
    cp = dict(step=7,manifest=str(area/"checkpoints/7/complete.json"))
    event = dict(kind="oom",level=1,variant=first["variant"],generation=1,labels=first["parts"][0]["labels"])
    h = j.transition(j.get(key),"blocked",reason="capacity_exhausted",checkpoint=cp,capacity_failures=[event])
    with pytest.raises(ValueError,match="协调器"):
        repair_reception(j,key,1,program)
    atomic_json(j.path/"authority/status.json",dict(at=time.time(),revision=21,executor=program["runq"]))
    with pytest.raises(ValueError,match="开工证据"):
        repair_reception(j,key,None,program)
    receipt = dict(task=key,generation=1,rank=0,variant=h["variant"],revision=18,
                   source_sha256="e022c5db4c18893917e1d1bcdbe8fc4ca0847a6b119ce6b8fa710ccbd2405bf9")
    for patch in ({"revision":21},{"generation":2},{"source_sha256":"unknown"},{"diagnostic":True}):
        atomic_json(area/"application-r0.json",dict(receipt,**patch))
        with pytest.raises(ValueError,match="开工证据"):
            repair_reception(j,key,None,program)
    atomic_json(area/"application-r0.json",receipt)
    with pytest.raises(ValueError,match="代次"):
        repair_reception(j,key,2,program)
    assert j.get(key)==h
    pending = repair_reception(j,key,1,program)
    assert pending["checkpoint"]==cp and pending["capacity_failures"]==[event]
    assert pending["capacity_floor"]==3 and pending["capacity_budget_start"]==1
    with pytest.raises(ValueError,match="代次"):
        repair_reception(j,key,None,program)
    assert not j.claim(pending,"instance",grant(3,18))
    assert not j.claim(pending,"instance",grant(0,21))
    current = j.claim(pending,"instance",grant(3,21))
    assert current and current["generation"]==2
    rows = attempt_history(j.path,j.path/"attempts",key,current["revision"])
    assert rows[0]["program"]==18 and rows[0]["oom"]=="oom" and rows[0]["failure_environment"]==1
    assert (rows[1]["restore"], rows[1]["restore_g"], rows[1]["capacity_basis"])==(7,1,"operator_floor")
    display_history(rows)
    assert "重派下限" in capsys.readouterr().out
