"""Contract boundaries for a new implementation fork using attested original weights."""
import csv
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from r3_window_fork import MODEL, rebind_budget_table, source_digest
from tide_worker_profile import admit_restore


def test_only_the_frozen_development_parent_can_cross_source():
    old, new = {"source_files": {"x": "old"}}, {"source_files": {"x": "new"}}
    reference = dict(source=source_digest(old), state_sha256="observed-state", tokens=2**20)
    task = dict(id="seed-1", source_identity=new, cpu_threads=4, foundation_parent=reference)
    cp = dict(task_id=task["id"], source_identity=old, state_sha256="observed-state",
              contract={"threads": 4}, tokens=2**20)
    worker = SimpleNamespace(contract=lambda t, _: {"threads": t["cpu_threads"]})
    profile = dict(backend="npu", threads=4)
    source, backend = admit_restore(cp, task, worker, profile, next_batch=64)
    assert source["source_identity"] == old and backend == "npu" and task["source_identity"] == new
    with pytest.raises(ValueError):
        admit_restore(cp, task, worker, profile)
    for wrong in (dict(task_id="other"), dict(tokens=0), dict(state_sha256="other"), dict(source_identity={})):
        with pytest.raises(ValueError):
            admit_restore({**cp, **wrong}, task, worker, profile, next_batch=64)
    with pytest.raises(ValueError):
        admit_restore({**cp, "contract": {"threads": 2}}, task, worker, profile, next_batch=64)


def test_published_budget_uses_exact_fork_task_names_and_direct_parents(tmp_path):
    p = tmp_path / "baseline.csv"
    keys = ("model", "task", "stage", "dependency")
    rows = [
        (MODEL, "seg/old/s0-prefix@1048576", "prefix", ""),
        (MODEL, "seg/old/s0-g64r4@1179648", "screen", "seg/old/s0-prefix@1048576"),
        (MODEL, "seg/old/s2-g64r4@12582912", "new_b", "seg/old/s2-prefix@1048576 + recipe/old"),
        ("other", "seg/unrelated/s0-prefix@1048576", "prefix", ""),
    ]
    with p.open("w", newline="") as out:
        writer = csv.writer(out)
        writer.writerows([keys, *rows])
    rebind_budget_table(p, "old", "new", {"cases": {"s0-g64r4": {"parent": {"sha256": "parent"}},
                                                    "s2-g64r4": {}}})
    with p.open(newline="") as f:
        result = list(csv.DictReader(f))
    assert [(r["task"], r["dependency"]) for r in result] == [
        ("seg/new/s0-g64r4@1179648", "parent"),
        ("seg/new/s2-g64r4@12582912", "seg/new/s2-prefix@1048576 + recipe/new"),
        ("seg/unrelated/s0-prefix@1048576", ""),
    ]
