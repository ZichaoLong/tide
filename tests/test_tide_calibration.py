from pathlib import Path
import sys
import time

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from tide_calibration_rules import persistent_reversals, seal_cohort
from tide_calibration_plan import SCREEN, FOLLOW, FORMAL, SEEDS, freeze_rule, pairs
from tide_calibration_products import replay_documents
from tide_portable import write
from tide_segmented_worker import block_chain, wait_for_selection


def recipe():
    cases = {
        f"s{i}-g{b}r{w}": {"prefix_case": None}
        for i in range(3)
        for b, w in ((2, 1), (16, 2))
    }
    cases["s2-prefix"] = {}
    cases["s2-g16r2"]["prefix_case"] = "s2-prefix"
    cases["s2-g2r1"]["prefix_case"] = "s2-prefix"
    return dict(
        original_batch=2, candidates=[(16, 2)], formal_sha256="native", cases=cases
    )


def sample(limit):
    points = {}
    for i, seed in enumerate(SEEDS[:2]):
        for b, w in ((2, 1), (16, 2)):
            points[f"s{i}-g{b}r{w}@{limit}"] = dict(
                seed=seed,
                model="m",
                parent=str(seed),
                coverage="docs" + str(seed),
                stream_rng="rng",
                tokens=limit,
                selection_tokens=16384,
                plan="frozen",
                nll=4 + i * 0.08 + (0.04 if b == 16 else 0),
                rate=b * 10,
                chip_hours=1,
                peak_mib=16000,
            )
    return points


def test_quality_compares_both_seeds_speed_and_the_actual_documents():
    p = recipe()
    end = sample(SCREEN)
    rule = freeze_rule(p, end, SCREEN)
    assert rule["batch"] == 16 and all(x["delta_nll"] > 0.02 for x in rule["pairs"])
    assert freeze_rule(p, end, SCREEN, {(16, 2)}) is None
    end["s1-g16r2@" + str(SCREEN)]["rate"] = 18
    assert freeze_rule(p, end, SCREEN) is None
    del end["s1-g16r2@" + str(SCREEN)]
    assert freeze_rule(p, end, SCREEN) is None
    end["s0-g16r2@" + str(SCREEN)]["coverage"] = "different"
    with pytest.raises(ValueError, match="exposures"):
        pairs(p, end, SCREEN, 0)


def test_ranking_vote_requires_both_seeds_and_the_same_two_configurations():
    r = dict(
        subject="m",
        control="c",
        tokens=FOLLOW,
        subject_batch=16,
        subject_ranks=2,
        control_batch=32,
        control_ranks=1,
        original_gap=-0.2,
        switched_gap=0.05,
        reversal=True,
        seed=SEEDS[0],
    )
    assert not persistent_reversals([r, {**r, "seed": SEEDS[1], "subject_batch": 8}])
    assert not persistent_reversals([r, {**r, "seed": SEEDS[1], "original_gap": 0.1}])
    assert persistent_reversals([r, {**r, "seed": SEEDS[1]}]) == {
        ("m", FOLLOW, 16, 2),
        ("c", FOLLOW, 32, 1),
    }


def test_confirmation_seals_all_new_formals_and_all_final_relations(tmp_path):
    sub = [{"id": f"m{i}"} for i in range(344)]
    controls = [{"id": "control"}]
    matches = [
        dict(subject_id=m["id"], control_id="control", kind=k)
        for m in sub
        for k in ("dense_total", "dense_active", "moe_joint")
    ]
    write(tmp_path / "model-manifest.json", dict(subjects=sub, models=sub + controls))
    write(tmp_path / "control-catalog.json", dict(models=controls, matches=matches))
    write(tmp_path / "stage-a-report.json", dict(status="passed"))
    rows = {m["id"]: dict(formal=True, binding=m["id"]) for m in sub + controls}
    d = {
        m: dict(model_binding=m, old_formal_sha256="old", batch=16, ranks=2)
        for m in rows
    }
    name = "s2-g16r2@" + str(FORMAL)
    end = {
        m: {
            name: dict(
                model=m,
                seed=SEEDS[2],
                tokens=FORMAL,
                selection_tokens=16384,
                nll=4.0,
                plan=m,
                batch=16,
                world=2,
                checkpoints=[{"sha256": "a"}, {"sha256": "b"}],
            )
        }
        for m in rows
    }
    assert (
        seal_cohort(tmp_path, rows, d, {**end, "m2": {}}, "manifest", "audit") is None
    )
    assert (
        len(seal_cohort(tmp_path, rows, d, end, "manifest", "audit")["models"]) == 345
    )
    end["m2"][name]["seed"] = SEEDS[0]
    with pytest.raises(ValueError, match="formal"):
        seal_cohort(tmp_path, rows, d, end, "manifest", "audit")
    write(
        tmp_path / "control-catalog.json",
        dict(models=controls, matches=matches[1:] + matches[-1:]),
    )
    with pytest.raises(ValueError, match="catalog"):
        seal_cohort(tmp_path, rows, d, end, "manifest", "audit")


def test_formal_document_replay_detects_another_training_stream():
    from pilotlab.worker import digest_tree

    class Store:
        def sample_batch(self, split, batch, n, rng):
            assert split == "train"
            return rng.integers(100, size=(batch, n + 1))

    s = Store()
    rng = np.random.default_rng(42)
    parent = {"tokens": 8, "stream": {"cursor": 4, "rng": rng.bit_generator.state}}
    block = s.sample_batch("train", 4, 4, rng)
    rec = dict(
        tokens=24,
        coverage=block_chain("00" * 32, block),
        stream_rng=digest_tree(rng.bit_generator.state),
    )
    case = dict(start=8, batch=4)
    task = dict(sequence_length=2, stream_chunks=2)
    assert np.array_equal(replay_documents(s, task, case, rec, parent), block)
    with pytest.raises(ValueError, match="replay"):
        replay_documents(s, task, case, {**rec, "coverage": "changed"}, parent)


def test_slow_selection_has_its_own_generation_scoped_host_barrier(
    tmp_path, monkeypatch
):
    import tide_segmented_worker as worker

    calls = []

    def finish(_):
        calls.append("rank zero completed selection")
        wait_for_selection(tmp_path, "plan", "case", 2, SCREEN, 0, time.time() + 2)

    monkeypatch.setattr(worker.time, "sleep", finish)
    wait_for_selection(tmp_path, "plan", "case", 1, SCREEN, 0, time.time() + 2)
    wait_for_selection(tmp_path, "plan", "case", 2, SCREEN, 1, time.time() + 2)
    assert len(calls) == 1
    with pytest.raises(ValueError, match="another generation"):
        wait_for_selection(tmp_path, "different", "case", 2, SCREEN, 1, time.time() + 2)
