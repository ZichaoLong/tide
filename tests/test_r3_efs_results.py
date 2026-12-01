import hashlib
import json
from pathlib import Path
import sys
import tarfile

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
from r3_efs.ledger import Ledger, bind, key, wire
from r3_efs.study import Study
from tide_efs import configure
from tide_efs_results import collect, export, verify_final


def hashed(body):
    return hashlib.sha256(body).hexdigest()


def test_detached_results_survive_fencing_and_late_original(tmp_path):
    release, run = tmp_path / "releases/v4", tmp_path / "runs/v4"
    state, checkpoints, results = (tmp_path / name for name in ("leases", "tensors", "reports"))
    mid, binding, fp, name = "example", "b" * 64, "f" * 64, "example-b-2026112011"
    study = dict(models={mid: dict(binding=binding)}, deadline=None, native={mid: dict(task=name, fingerprint=fp)},
                 completed={}, endpoints={})
    for path, obj in (("study.json", study), ("audit/paths.json", {}), ("campaign/campaign/model-manifest.json", {}),
                      ("campaign/campaign/control-catalog.json", {}), ("campaign/campaign/stage-a-report.json", {})):
        bind(release / path, obj)
    files = {str(p.relative_to(release)): dict(sha256=hashed(p.read_bytes())) for p in release.rglob("*.json")}
    bind(release / "release.json", dict(schema="tide-r3-efs/v4", production="p", files=files))
    manifest = dict(schema="tide-r3-efs-run/v4", release=hashed((release / "release.json").read_bytes()),
                    production="p", deadline=None)
    bind(run / "manifest.json", manifest)
    configure(run, dict(state=state, checkpoints=checkpoints, results=results), manifest, study["models"], None)
    (checkpoints / "objects").mkdir()
    (checkpoints / "objects" / fp).write_bytes(b"weight-body-not-for-export")
    bind(results / "sessions/example/unbounded-log.json", {"log": "excluded"})
    ledger = Ledger(state, "worker1")
    schedule = dict(mode="first-results", fillers=False, prefer_models=[mid])
    bind(state / "strategies" / (hashed(wire(schedule)) + ".json"), schedule)
    bind(state / "strategy.json", schedule)
    def pack(label):
        target = tmp_path / (label + ".tar.gz")
        status = export(run, release, state, checkpoints, results, target)
        assert target.with_name(target.name + ".sha256").read_text() == f"{hashed(target.read_bytes())}  {target.name}\n"
        with tarfile.open(target) as tar:
            assert not any("objects/" in p or "unbounded-log" in p for p in tar.getnames())
            comparisons = json.load(tar.extractfile("comparisons.json"))
            assert json.load(tar.extractfile("state/strategy.json")) == schedule
            assert json.load(tar.extractfile("summary.json"))["status"] == status["status"]
        return status, comparisons[mid]

    recipe = dict(model=mid, model_binding=binding, batch=4, ranks=1)
    bind(state / "decisions" / (binding + ".json"), recipe)
    ep = dict(case="s2-g4r1", tokens=12 * 2**20, model=mid, nll=2.0, selection_tokens=16384,
              world=1, seed=2026112011, plan="plan", checkpoints=[{"sha256": "c" * 64}])
    seg = f"seg/{binding}/{ep['case']}@{ep['tokens']}"
    old = ledger.claim(seg, 1)
    ledger.decide(old, "blocked", reason="failed")
    ledger.retry_blocked(seg, 1)
    retried = ledger.claim(seg, 2)
    ledger.decide(retried, "completed", product=dict(endpoint=ep, records={"done-0.json": {}}, attempt=retried.token))
    first, comp = pack("interim")
    assert first["generations"] == {"completed": 1, "blocked": 1} and not first["blocked"] and first["status"] == "partial"
    assert comp["selected_nll"] == 2.0 and comp["delta"] is None
    with tarfile.open(tmp_path / "interim.tar.gz") as tar:
        assert json.load(tar.extractfile("results/accepted/" + key(seg) + ".json"))["generation"] == 2
        assert "results/final.json" not in tar.getnames()
    assert not (results / "accepted").exists()

    seal = dict(models={mid: dict(selection_nll=2.0, decision_sha256=hashed(wire(recipe)), binding=binding,
                                 case=ep["case"], seed=ep["seed"], plan=ep["plan"], tokens=ep["tokens"],
                                 checkpoint_sha256=["c" * 64])})
    bind(results / "cohort.json", seal)
    ctl = Study.__new__(Study)
    ctl.finished, ctl.seal, ctl.models, ctl.confirmed, ctl.results, ctl.ledger = False, seal, study["models"], {}, results, ledger
    assert not ctl.finish()
    confirmation = ledger.claim("held/" + mid, 1)
    held = dict(model=mid, seal=hashed(wire(seal)), binding=binding, plan=ep["plan"], seed=ep["seed"], parent="c"*64,
                queue_key=confirmation.token, training_tokens=0, finite_parameters=True, causality=dict(within_tolerance=True),
                confirmation=dict(nll=2.1, tokens=131072, split="confirmation", status="completed"))
    ledger.decide(confirmation, "completed", product=held)
    ctl.confirmed[mid] = held
    assert ctl.finish()
    before, _ = pack("required")
    assert before["status"] == "final" and before["confirmations"] == 1 and before["paired"] == 0

    claim = ledger.claim(name, 1)
    output = checkpoints / "attempts" / claim.token / "output"
    body = dict(task_sha256=fp, model_id=mid, id=name, status="completed", checkpoint={"sha256": "c" * 64},
                training={"tokens": 12 * 2**20}, validation_final={"nll": 2.5, "tokens": 16384})
    bind(output / "result.json", body)
    bind(output / "project-verdict.json", dict(fingerprint=fp, status="completed", task=name))
    ledger.decide(claim, "completed", product=dict(nll=2.5, fingerprint=fp, checkpoint="c" * 64,
                  result=hashed(wire(body)), attempt=claim.token))
    last, row = pack("settled")
    assert last["paired"] == 1 and row["delta"] == -0.5
    detached = tmp_path / "another_client"
    with tarfile.open(tmp_path / "settled.tar.gz") as tar:
        tar.extractall(detached, filter="data")
    def check_detached():
        return collect(None, detached / "run", detached / "release", detached / "state", None,
                       detached / "results", detached=detached)
    assert check_detached()["status"] == "final"
    decision_path = detached / "state/tasks" / key(seg) / "2/decision.json"
    accepted_path = detached / "results/accepted" / (key(seg) + ".json")
    originals = {p: p.read_bytes() for p in (decision_path, accepted_path)}
    for path, saved in originals.items():
        changed = json.loads(saved)
        changed["product"]["endpoint"]["checkpoints"][0]["sha256"] = "d" * 64
        path.write_bytes(wire(changed))
    with pytest.raises(ValueError, match="各 rank 端点"):
        check_detached()
    for path, saved in originals.items():
        path.write_bytes(saved)
    (detached / "comparisons.json").write_text("{}")
    with pytest.raises(ValueError, match="配对表"):
        check_detached()
    with pytest.raises(ValueError, match="输出已存在"):
        pack("settled")
    (output / "result.json").write_text(json.dumps({**body, "status": "changed"}))
    with pytest.raises(ValueError, match="验收记录不符"):
        pack("corrupt")
    assert not (tmp_path / "corrupt.tar.gz").exists()
    with pytest.raises((ValueError, FileNotFoundError)):
        export(run, release, checkpoints, state, results, tmp_path / "wrong.tar.gz")


def test_v1_final_requires_every_original_and_its_paired_value():
    recipes = {"m": {"batch": 8, "ranks": 2}}
    decision = hashed(wire(recipes["m"]))
    seal = {"models": {"m": {"selection_nll": 2.0, "decision_sha256": decision}}}
    old = {"m": {"nll": 2.5, "fingerprint": "old"}}
    row = dict(selected_nll=2.0, confirmation=2.1, original_nll=2.5, original="old", delta=-0.5, decision=decision)
    final = dict(schema="tide-r3-efs-final/v1", cohort=hashed(wire(seal)), comparisons={"m": row})
    args = (final, seal, recipes.keys(), recipes)
    verify_final(*args, old, {"m": 2.0}, {"m": 2.1})
    with pytest.raises(ValueError, match="缺少原配方"):
        verify_final(*args, {}, {"m": 2.0}, {"m": 2.1})
    row["delta"] = 0.0
    with pytest.raises(ValueError, match="配对结果不一致"):
        verify_final(*args, old, {"m": 2.0}, {"m": 2.1})
