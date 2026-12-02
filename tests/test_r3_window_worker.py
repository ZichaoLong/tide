"""Exercise producer-to-transfer wiring without importing a tensor runtime or starting a job."""

import sys
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import r3_window_target as target
import r3_window_worker as window
from tide_segmented_worker import check_engineering_state


@pytest.mark.parametrize("extra,expected", [([], float("inf")), (["--deadline-unix", "1234"], 1234)])
def test_worker_deadline_is_optional(monkeypatch, extra, expected):
    seen = []
    argv = ["worker", "rank", "--manifest", "plan", "--release", "release", "--objects", "objects",
            "--work-dir", "run", "--task", "task", "--generation", "1", *extra]
    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.setattr(window, "run_rank", lambda a: seen.append(a.deadline_unix))
    window.main()
    assert seen == [expected]


def frozen_study(root, maximum=16):
    release = root / "release"
    objects = root / "objects"
    objects.mkdir()
    basic = release / "payload/bases/base/base.json"
    window.publish(basic, {"files": {}})
    seed = window.SEEDS[0]
    task = {
        "seed": seed,
        "batch_size": 4,
        "sequence_length": 128,
        "stream_chunks": 4,
        "allow_confirmation": False,
    }
    shape = {"threads": 4, "task": "train", "eval_tokens": 16384}
    spec = {
        "model": "paired",
        "source": "base",
        "source_manifest": window.file_sha(basic),
        "cloud_runtime": {"python": "3.11"},
        "original_batch": 4,
        "candidates": [[8, 2], [maximum, 4]],
        "tasks": {"train": task},
        "cases": {
            "s0-prefix": dict(shape, kind="prefix", batch=4, ranks=1, start=0, target=window.MI),
            "s0-g8r2": dict(
                shape,
                kind="development",
                batch=8,
                ranks=2,
                start=window.MI,
                target=2 * window.MI,
                prefix_case="s0-prefix",
            ),
        },
    }
    binding = window.digest(spec)
    window.publish(release / "specs" / (binding + ".json"), spec)
    study = {"models": {"paired": {"binding": binding}}, "paused": {}, "endpoints": {}}
    window.publish(release / "study.json", study)
    window.publish(release / "objects.json", {})
    files = {str(f.relative_to(release)): {"sha256": window.file_sha(f)} for f in release.rglob("*.json")}
    window.publish(release / "release.json", {"files": files})
    jobs = {}
    for mode, start, end in [
        ("prefix", 0, window.MI),
        ("probe", window.MI, window.MI + maximum * 8 * 128),
        ("screen", window.MI, window.SCREEN),
        ("anchor", window.SCREEN, window.ANCHOR),
    ]:
        name = "s0-prefix" if mode == "prefix" else "s0-g8r2"
        case = spec["cases"][name]
        job = {
            "id": f"{mode}-{binding[:12]}-{name}",
            "mode": mode,
            "seed": seed,
            "binding": binding,
            "model": "paired",
            "case": name,
            "batch": case["batch"],
            "ranks": case["ranks"],
            "threads_per_rank": 4,
            "eval_tokens": 0 if mode == "anchor" else 16384,
            "start_tokens": start,
            "target_tokens": end,
            "dependencies": [],
            "input_checkpoints": [],
        }
        if mode != "prefix":
            dep = "screen" if mode == "anchor" else "prefix"
            job[dep + "_job"] = jobs[dep]["id"]
            job["dependencies"] = [jobs[dep]["id"]]
        jobs[mode] = job
    run = root / "run"
    window.publish(run / "window.json", {"tasks": list(jobs.values())})
    return SimpleNamespace(
        release=release,
        run=run,
        objects=objects,
        jobs=jobs,
        spec=spec,
        study=study,
        rows={j["id"]: j for j in jobs.values()},
    )


def synthetic_rank_output(ctx, mode, generation=1):
    """Write the same producer inputs as a segmented rank, using tiny, distinct checkpoint bodies."""
    job = ctx.jobs[mode]
    root = window.receipt_file(ctx.run, job["id"]).parent
    with window.admission(root, generation, 0):
        setup = window.prepare_generation(ctx.run, ctx.release, ctx.objects, job, ctx.rows, generation)
    area = Path(setup["area"])
    out = area / "out" / job["case"]
    case = ctx.spec["cases"][job["case"]]
    parent = (
        None if mode == "prefix" else window.read(area / "out/s0-prefix/prefix.json")["checkpoint"]["sha256"]
    )
    begin, end = job["start_tokens"], job["target_tokens"]
    cover = window.digest(["coverage", end])
    profile = {
        "site": window.SITE,
        "backend": "npu",
        "runtime": ctx.spec["cloud_runtime"],
        "requested_threads": 4,
        "threads": 4,
        "intraop": 4,
        "interop": 1,
    }
    steps = case["start"] // 512 + (end - case["start"]) // (128 * job["batch"])
    common = {
        "plan": setup["execution_plan"],
        "case": job["case"],
        "parent": parent,
        "tokens": end,
        "steps": steps,
        "seed": job["seed"],
        "batch": job["batch"],
        "world": job["ranks"],
        "allocation": "test-instance",
        "generation": generation,
        "execution_profile": profile,
        "runtime": ctx.spec["cloud_runtime"],
    }
    parts = []
    for rank in range(job["ranks"]):
        p = out / "checkpoints" / f"g{generation}-t{end}-r{rank}.pt"
        p.parent.mkdir(exist_ok=True)
        p.write_bytes(f"{mode}/{generation}/{rank}/{end}".encode())
        usage = {
            "task": job["id"],
            "begin": begin,
            "end": end,
            "seconds": 100.0 + rank,
            "peak_hbm_bytes": 2**20 * (100 + rank),
            "peak_ram_bytes": 2**20 * (200 + rank),
        }
        part = {
            "tokens": end,
            "coverage": cover,
            "parameters": window.digest(["parameters", end]),
            "generation": generation,
            "task_id": case["task"],
            "path": str(p),
            "sha256": window.file_sha(p),
            "state_sha256": window.digest([rank, mode, generation, end]),
            "execution_profile": profile,
            "window_usage": usage,
        }
        parts.append(part)
        rank_done = dict(
            common,
            rank=rank,
            chip=5 + rank,
            job=str(88 + rank),
            window_usage=usage,
            elapsed_seconds=120.0 + rank,
            memory={
                "npu_peak_reserved_bytes": usage["peak_hbm_bytes"],
                "cpu_rss_peak_bytes": usage["peak_ram_bytes"],
            },
        )
        window.publish(out / window.done_tag(case, end, rank), rank_done)
        if rank == 0 and job["eval_tokens"]:
            selection = {
                "split": "selection",
                "tokens": 16384,
                "status": "completed",
                "nll": 2.3,
                "seconds": 6.0,
            }
            window.publish(
                out / f"selection-{end}.json",
                dict(rank_done, selection=selection, coverage=cover, stream_rng=window.digest(["rng", end])),
            )
    window.publish(
        out / "resume.json",
        {
            "plan": common["plan"],
            "case": job["case"],
            "tokens": end,
            "ranks": parts,
            "coverage": cover,
            "elapsed_seconds": 100.0,
            "window_usage": parts[0]["window_usage"],
        },
        replace=True,
    )
    if mode == "prefix":
        window.publish(out / "prefix.json", {"plan": common["plan"], "tokens": end, "checkpoint": parts[0]})
    return setup


@pytest.mark.parametrize("maximum,extra", [(16, 16384), (32, 32768), (64, 65536)])
def test_probes_have_same_exposure_per_model_and_only_their_own_plan(tmp_path, maximum, extra):
    ctx = frozen_study(tmp_path, maximum)
    j = ctx.jobs["probe"]
    _, spec, _ = window.scientific_input(j, ctx.release)
    original, engineering = window.plan_identity(j, spec, ctx.release)
    assert window.digest(engineering) != original and j["target_tokens"] - j["start_tokens"] == extra
    assert window.plan_identity(ctx.jobs["screen"], spec, ctx.release)[0] == original
    for changes in (
        {"seed": 2026112011},
        {"target_tokens": window.MI + 4 * extra},
        {"input_checkpoints": ["f" * 64]},
    ):
        with pytest.raises(ValueError):
            window.scientific_input(dict(j, **changes), ctx.release)
    p = SimpleNamespace(mode="probe")
    check_engineering_state({"engineering_plan": "A"}, p, "A", resume=True)
    for payload, mode, plan, resume in [
        ({"engineering_plan": "A"}, p, "B", True),
        ({}, p, "A", True),
        ({"engineering_plan": "A"}, None, "A", False),
        ({"engineering_plan": "A"}, SimpleNamespace(mode="screen"), "A", True),
    ]:
        with pytest.raises(ValueError):
            check_engineering_state(payload, mode, plan, resume=resume)


def test_producer_chain_reaches_target_import_and_binds_anchor_to_screen(tmp_path, monkeypatch):
    ctx = frozen_study(tmp_path)
    controller = {}
    for mode, job in ctx.jobs.items():
        setup = synthetic_rank_output(ctx, mode)
        window.complete(ctx.run, ctx.release, job, setup, 1)
        result = window.validate_result(ctx.run, job, ctx.release)
        assert result["measurements"]["train_tokens"] == job["target_tokens"] - job["start_tokens"]
        assert result["measurements"]["selection_tokens"] == job["eval_tokens"]
        if mode == "anchor":
            assert "prefix_job" not in job and result["prefix_job"] == ctx.jobs["prefix"]["id"]
            assert result["screen_ancestry"] == window.screen_ancestry(
                window.read(window.receipt_file(ctx.run, ctx.jobs["screen"]["id"]))
            )
        controller[job["id"]] = {
            "state": "accepted",
            "generation": 1,
            "devices": list(range(5, 5 + job["ranks"])),
            "result_sha256": window.file_sha(window.receipt_file(ctx.run, job["id"])),
        }
    window.publish(ctx.run / "controller.json", {"tasks": controller})
    monkeypatch.setattr(target, "V5", window.file_sha(ctx.release / "release.json"))
    data = dict(deepcopy(ctx.study), warm_starts={})
    bodies, transfer, observations = target.stage_evidence(
        tmp_path / "v6", ctx.release, data, {}, ctx.run, None
    )
    assert {r["mode"]: r["status"] for r in transfer["tasks"]} == {
        "probe": "engineering_only",
        "screen": "engineering_only",
        "prefix": "admitted",
        "anchor": "admitted",
    }, transfer["tasks"]
    assert len(bodies) == 3 and len(observations) == 4 and len(data["warm_starts"]) == 1
    job = ctx.jobs["anchor"]
    fn = window.receipt_file(ctx.run, job["id"])
    intact = window.read(fn)
    full = ctx.run / intact["checkpoints"][0]["path"]
    full.write_bytes(b"damage")
    with pytest.raises(ValueError, match="absent or changed"):
        window.validate_result(ctx.run, job, ctx.release)
    assert window.validate_result(ctx.run, job, ctx.release, check_bodies=False)["tokens"] == window.ANCHOR
    for mutate in [
        lambda r: r["screen_ancestry"]["states"].reverse(),
        lambda r: r["records"]["resume.json"]["ranks"].pop(),
        lambda r: r["records"]["resume.json"]["ranks"][0].update(generation=2),
        lambda r: r["records"]["resume.json"]["ranks"][0].update(task_id="s2-formal"),
        lambda r: r["records"][window.done_tag(ctx.spec["cases"][job["case"]], window.ANCHOR, 1)].update(
            seed=1
        ),
    ]:
        changed = deepcopy(intact)
        mutate(changed)
        window.publish(fn, changed, replace=True)
        with pytest.raises(ValueError):
            window.validate_result(ctx.run, job, ctx.release, check_bodies=False)


def test_stale_attempt_cannot_publish_and_good_checkpoint_survives_retry(tmp_path):
    ctx = frozen_study(tmp_path)
    j = ctx.jobs["prefix"]
    setup = synthetic_rank_output(ctx, "prefix", 1)
    path = window.receipt_file(ctx.run, j["id"])
    with window.admission(path.parent, 2, 0):
        recovered = window.prepare_generation(ctx.run, ctx.release, ctx.objects, j, ctx.rows, 2)
    a = window.read(Path(recovered["area"]) / "out" / j["case"] / "resume.json")
    assert a["tokens"] == window.MI and a["ranks"][0]["generation"] == 1
    with pytest.raises(ValueError, match="stale attempt"):
        window.complete(ctx.run, ctx.release, j, setup, 1)
    assert not path.exists()
    with pytest.raises(ValueError, match="stale worker"), window.admission(path.parent, 1, 0):
        pass
    Path(a["ranks"][0]["path"]).write_bytes(b"bad")
    with window.admission(path.parent, 3, 0):
        fallback = window.prepare_generation(ctx.run, ctx.release, ctx.objects, j, ctx.rows, 3)
    assert not (Path(fallback["area"]) / "out" / j["case"] / "resume.json").exists()
    diagnostic = window.read(path.parent / "generations/3/recovery.json")
    assert diagnostic["source"] == "original work-order input" and diagnostic["rejected"]


def test_window_stop_and_timing_resume_are_rank_local(tmp_path, monkeypatch):
    ctx = frozen_study(tmp_path)
    j = ctx.jobs["screen"]
    owner = window.Window(j, tmp_path, 2, float("inf"))
    prev = {
        "task": j["id"],
        "begin": window.MI,
        "end": window.MI + 1024,
        "seconds": 14.0,
        "peak_ram_bytes": 50,
        "peak_hbm_bytes": 40,
        "peak_allocated_bytes": 32,
    }
    owner.begin({}, None, 0, 1, window.MI + 1024, {"window_usage": prev})
    monkey = SimpleNamespace(
        device_memory=lambda _: {"npu_peak_reserved_bytes": 64, "cpu_rss_peak_bytes": 42}
    )
    sample = owner.measured(window.MI + 1024, monkey)["window_usage"]
    assert sample["peak_allocated_bytes"] == 32
    separate = window.Window(j, tmp_path, 2, float("inf"))
    separate.begin({}, None, 0, 1, window.MI + 1024, {"window_usage": {**prev, "task": "parent"}})
    assert "peak_allocated_bytes" not in separate.measured(window.MI + 1024, monkey)["window_usage"]
    assert (sample["begin"], sample["seconds"], sample["peak_ram_bytes"], sample["peak_hbm_bytes"]) == (
        window.MI,
        14.0,
        50,
        64,
    )
    evaluation_driver = SimpleNamespace(STOP=False)
    monkeypatch.setitem(sys.modules, "pilotlab.worker3", evaluation_driver)
    owner.signal()
    assert owner.any_rank(owner.stopping()) and evaluation_driver.STOP
    with pytest.raises(InterruptedError):
        owner.pause(sample["end"], 2)
    assert window.read(tmp_path / "progress.json")["state"] == "paused"


def test_generation_waits_for_every_live_rank(tmp_path):
    with window.admission(tmp_path, 1, 1):
        with window.admission(tmp_path, 1, 0):
            assert window.read(tmp_path / "generation.json")["generation"] == 1
        with pytest.raises(BlockingIOError), window.admission(tmp_path, 2, 0):
            pass
    with window.admission(tmp_path, 2, 0):
        assert window.read(tmp_path / "generation.json")["generation"] == 2


def test_preparation_failure_and_pause_release_waiting_peers(tmp_path):
    missing = tmp_path / "prepared.json"
    assert not window.wait_for([missing], float("inf"), stopped=lambda: True)
    failed = tmp_path / "failed.json"
    window.publish(failed, {"error": "no canonical source body"})
    with pytest.raises(RuntimeError, match="no canonical source body"):
        window.wait_for([missing], float("inf"), failed=failed)


def test_restart_validation_uses_exposure_across_admission_retries(tmp_path):
    import r3_window_worker as w

    job = dict(mode="screen", id="validation", start_tokens=w.MI, batch=64,
               eval_tokens=16384, verify_restart_after_updates=4)
    quantum = 64 * 128
    window = w.Window(job, tmp_path, 3, float("inf"))
    window.begin(dict(sequence_length=128), None, 0, 4, w.MI, None)
    for count in range(4):
        assert not window.stopping()
        window.add_step(0)
    assert window.stopping()
    resumed = w.Window(job, tmp_path, 4, float("inf"))
    resumed.begin(dict(sequence_length=128), None, 0, 4, w.MI + 4 * quantum, None)
    for count in range(8):
        resumed.add_step(0)
    assert not resumed.stopping()
