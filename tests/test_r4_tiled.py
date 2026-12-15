"""Verify R4's one-way recovery boundary, field filter, and mixed release provenance."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path

import pytest

from pilotlab.r4_campaign import initial_tasks
from pilotlab.r4_train import execution_model
from pilotlab.r4_train_state import compatible_contract
from scripts import r4_decisions, r4_report
from scripts.remote_site.retry_reasons import TILED_TASKS, tiled_failure


ROOT = Path(__file__).resolve().parents[1]
PLAN = json.loads((ROOT / "docs/evidence/r4/research.json").read_bytes())


def test_frozen_models_and_targeted_retry():
    specs = json.loads((ROOT / "docs/evidence/r4/models.json").read_bytes())
    old = deepcopy(specs)
    large = {f"scale-timed-{kind}-d{width}-n64-{budget}"
             for kind in ("local", "rewired") for width in (192, 256) for budget in ("fixed", "growing")}
    tasks = {d["id"] for d in initial_tasks(PLAN)
             if d["family"] in large and d["metadata"]["r4"]["stage"] == "exploration24"}
    assert tasks == TILED_TASKS and len(tasks) == 8
    for model, spec in specs.items():
        actual = execution_model(spec)
        if model in large and "-d256-" in model:
            assert actual == dict(spec, config=dict(spec["config"], checkpoint_reception=True))
        else:
            assert spec is actual
    assert specs == old
    event = dict(revision=7, phase="forward", category="OOM", fact="need=9.72gib free=7.28gib scaled_arithmetic.py:69")
    for task in tasks:
        assert tiled_failure(task, [event], {"OOM"})
        for bad in (dict(revision=8), dict(phase="backward"), dict(fact="scaled_arithmetic.py:670")):
            assert not tiled_failure(task, [event, dict(event, **bad)], {"OOM"})
        assert not tiled_failure(task, [event], {"OOM", "NUMERIC"})
    assert not tiled_failure("control", [event], {"OOM"})


def test_checkpoint_compatibility_is_one_way_and_only_the_approved_source_changes():
    old = dict(source=r4_report.LEGACY_SOURCE, dataset_id="one", model_sha256="two", seed=3, betas=[.9, .999])
    new = dict(old, source=r4_report.TILED_SOURCE)
    assert compatible_contract(old, new) and compatible_contract(new, new)
    assert not compatible_contract(new, old)
    for bad in (dict(seed=4), dict(dataset_id="other"), dict(source="0"*64), dict(model_sha256="third"),
                dict(betas=[.8, .999]), dict(unexpected=True)):
        assert not compatible_contract(dict(old, **bad), new)


def test_mixed_field_return_requires_matching_source_version_and_release(monkeypatch):
    packet = dict(batch=PLAN["batch"], site="site", baseline=r4_report.FIELD_BASE, implementation=r4_report.FIELD_IMPLEMENTATION,
                  programs={}, tasks={}, members={}, decisions={})
    for revision in (7, 8):
        manifest = dict(kind="program", base=packet["baseline"], implementation=packet["implementation"],
                        batch=packet["batch"], revision=revision, application_sha256="a"*64, runq="b"*40,
                        files={"app/tide/model.py": dict(sha256=str(revision)*64), "app/unrelated": dict(sha256="0"*64)})
        release = hashlib.sha256((json.dumps(manifest, separators=(",", ":"), sort_keys=True) + "\n").encode()).hexdigest()
        source = r4_report.program_source(manifest)
        assert source == r4_report.digest({"tide/model.py": str(revision)*64})
        monkeypatch.setattr(r4_report, "LEGACY_SOURCE" if revision == 7 else "TILED_SOURCE", source)
        packet["programs"][release] = manifest
        packet["tasks"][str(revision)] = dict(program_revision=revision, release=release,
            application_sha256="a"*64, runq_commit="b"*40, fields=dict(resources=dict(model_source_sha256=source)))
    packet["tasks"]["8"]["fields"]["resources"]["restored_model_source_sha256"] = r4_report.LEGACY_SOURCE
    r4_decisions.validate_return(PLAN, packet)
    for mutation in ("digest", "revision", "unknown", "wrong_install", "reverse"):
        changed = deepcopy(packet)
        row = changed["tasks"]["8"]
        if mutation == "digest":
            row["fields"]["resources"]["model_source_sha256"] = r4_report.LEGACY_SOURCE
        if mutation == "revision":
            row["program_revision"] = 7
        if mutation == "unknown":
            changed["programs"][row["release"]]["files"]["app/tide/model.py"]["sha256"] = "c"*64
        if mutation == "wrong_install":
            row["release"] = "d"*64
        if mutation == "reverse":
            changed["tasks"]["7"]["fields"]["resources"]["restored_model_source_sha256"] = r4_report.TILED_SOURCE
        with pytest.raises(ValueError):
            r4_decisions.validate_return(PLAN, changed)
