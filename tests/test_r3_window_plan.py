"""Frozen calibration workload, independent of the accelerator and the queue."""

import hashlib
import io
import os
import sys
import tarfile
from collections import Counter
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from r3_window_objects import install
from r3_window_plan import (
    ANCHOR,
    DEEP,
    K8,
    MI,
    SCREEN,
    freeze,
    replay,
    reservations,
    summary,
)


def test_replay_respects_group_and_single_host_dependencies():
    tasks = [
        dict(id="four", ranks=4, priority=1, dependencies=[], expected_seconds=1800),
        dict(id="first", ranks=1, priority=2, dependencies=[], expected_seconds=3600),
        dict(id="second", ranks=4, priority=3, dependencies=["first"], expected_seconds=3600),
    ]
    assert replay(tasks, startup_seconds=0) == {"wall_hours": 2.0, "chip_hours": 7.0}
    with pytest.raises(ValueError):
        replay([dict(tasks[0], dependencies=["missing"])])


def test_archive_rejects_bad_bytes_and_rechecks_existing_copy(tmp_path):
    payload = b"checkpoint"
    sha = hashlib.sha256(payload).hexdigest()
    archive, dest = tmp_path / "input.tar", tmp_path / "objects"
    catalog = {sha: {"size": len(payload)}}
    with tarfile.open(archive, "w") as tar:
        f = tarfile.TarInfo("objects/sha256/" + sha)
        f.size = len(payload)
        tar.addfile(f, io.BytesIO(payload))
    assert install(archive, catalog, [sha], dest)["bytes"] == len(payload)
    (dest / sha).write_bytes(b"x" * len(payload))
    with pytest.raises(ValueError, match="changed object"):
        install(archive, catalog, [sha], dest)


def test_per_rank_hbm_floor_and_unknown_shape():
    base = dict(batch=16, ranks=4, threads=4, ram_mib=65536, hbm_mib=12000)
    assert reservations(base, K8, {}, {})["hbm_mib_per_rank"] == 48 * 1024
    observed = {8: 31.06 * 1024}
    assert reservations(dict(base, batch=64), DEEP, {}, observed)["hbm_mib_per_rank"] == 60 * 1024
    assert reservations(dict(base, batch=16, ranks=2), DEEP, {}, observed)["hbm_mib_per_rank"] == 38 * 1024
    assert reservations(dict(base, hbm_mib=64000), K8, {}, {})["hbm_mib_per_rank"] == 64000


def test_real_frozen_matrix_if_installed():
    root = Path(os.environ.get("TIDE_R3_V5_INPUT", Path.home() / "r3-v5"))
    if not (root / "tide-r3-efs-v5-tasks.json").exists():
        pytest.skip("the audited 8,886-row R3 fixture is external")
    data = freeze(root / "releases/r3-efs-v5", root / "tide-r3-efs-v5-tasks.json")
    rows = data["tasks"]
    assert data["stop_condition"] == "selected_tasks_terminal"
    assert data["planning_reference_hours"] == [48, 60] and "duration_seconds" not in data
    assert data["thresholds"] == {"120": 25, "144": 17, "168": 11, "240": 2}
    assert len(rows) == len({r["id"] for r in rows}) == 136
    assert {r["seed"] for r in data["models"]} == {2026112001}
    assert Counter(m["probe_tokens"] for m in data["models"]) == {16384: 15, 32768: 7, 65536: 3}
    assert [r["ranks"] for r in rows[:5]] == [4, 1, 1, 1, 1]
    assert all(not r["dependencies"] for r in rows[:5])
    assert len(data["matched_controls"][DEEP]) == 2
    assert all(r["eval_tokens"] == (0 if r["mode"] == "anchor" else 16384) for r in rows)
    assert all(
        r["target_tokens"] == ANCHOR and r["start_tokens"] == SCREEN for r in rows if r["mode"] == "anchor"
    )
    assert all(r["start_tokens"] == MI for r in rows if r["mode"] in ("probe", "screen"))
    assert not any(r["mode"] == "probe" and r["model"] == DEEP for r in rows)
    result = summary(data)
    assert result["tiers"]["primary"]["modes"] == {"probe": 78, "screen": 18, "prefix": 10}
    assert result["simulated"]["primary"]["1.0"]["wall_hours"] < 48
    assert result["simulated"]["primary"]["0.8"]["wall_hours"] > 48
