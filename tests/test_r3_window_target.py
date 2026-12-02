"""CPU-only checks of the local-window to single-target scientific handoff."""

import hashlib
from pathlib import Path
import sys
import tarfile
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import r3_window_target as target
from r3_efs.assets import put, read, sha
from r3_efs.ledger import Ledger, key
from r3_efs.study import Study
from tide_calibration_plan import SCREEN, FOLLOW


def test_warm_anchor_only_after_identical_target_screen_or_retry_from_native(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "pilotlab"))
    from r3_efs.node import fail_attempt

    arm = "s0-g4r2"
    b = key("binding")
    states = [key("rank0 state"), key("rank1 state")]
    coverage = key("coverage")
    anchor = {
        "screen_ancestry": dict(plan=key("plan"), case=arm, tokens=SCREEN, coverage=coverage, states=states),
        "resume": {"tokens": target.ANCHOR, "ranks": [{"sha256": key("blob-0")}, {"sha256": key("blob-1")}]},
        "result_sha256": key("local-job"),
    }
    s = Study.__new__(Study)
    s.directory = tmp_path
    store = tmp_path / "objects"
    store.mkdir()
    s.object_dirs = (store, tmp_path / "checkpoints" / "objects")
    s.data = {"paused": {}, "warm_starts": {b + "/" + arm: anchor}}
    s.products = {}
    assert s.initial_resume(b, arm, FOLLOW) is None
    real = dict(
        plan=key("plan"),
        case=arm,
        tokens=SCREEN,
        coverage=coverage,
        efs_timing=[{"site": "target"}],
        checkpoints=[{"state_sha256": h} for h in states],
    )
    product = {"endpoint": real}
    s.products[b, f"{arm}@{SCREEN}"] = product
    assert s.initial_resume(b, arm, FOLLOW) is None
    product["attempt"] = "target-generation"
    assert s.initial_resume(b, arm, SCREEN) is None
    (store / key("blob-0")).write_bytes(b"present")
    assert s.initial_resume(b, arm, FOLLOW) is None
    (store / key("blob-1")).write_bytes(b"present")
    assert s.initial_resume(b, arm, FOLLOW) == anchor["resume"]
    real["checkpoints"][1]["state_sha256"] = key("different optimizer/RNG")
    assert s.initial_resume(b, arm, FOLLOW) is None
    real["checkpoints"][1]["state_sha256"] = states[1]
    ledger = Ledger(tmp_path, "owner")
    claim = ledger.claim(f"seg/{b}/{arm}@{FOLLOW}", 1)
    cp = tmp_path / "work"
    put(
        cp / "local-anchor.json",
        dict(binding=b, case=arm, tokens=target.ANCHOR, result=anchor["result_sha256"]),
    )
    engine = SimpleNamespace(folder=lambda _: cp, recovery=lambda _: {"record": {"tokens": target.ANCHOR}})
    fail_attempt(engine, ledger, claim, None, 0, RuntimeError("test restore failure"))
    rec = read(ledger.files(claim.task, 1) / "decision.json")
    assert rec["status"] == "retry" and rec["recovery"] is None
    assert s.initial_resume(b, arm, FOLLOW) is None


def test_publish_contains_exact_verified_bodies_and_no_active_state(tmp_path):
    root = tmp_path / "prepared"
    rel = root / target.RELEASE
    for name in ("FIELD-GUIDE.md", "input-checksums.sha256"):
        rel.mkdir(parents=True, exist_ok=True)
        (rel / name).write_text(name)
    obj = b"one required body"
    h = hashlib.sha256(obj).hexdigest()
    put(rel / "objects.json", {h: {"roles": ["data"], "size": len(obj)}})
    files = target.inventory(rel)
    put(rel / "release.json", {"files": files})
    put(root / target.RUN / "manifest.json", {"release": sha(rel / "release.json")})
    put(root / target.RUN / "state/tasks/private.json", {"unrelated": True})
    objects = root / target.OBJECTS
    objects.mkdir(parents=True)
    (objects / h).write_bytes(b"different")
    dst = tmp_path / "one.tar"
    with pytest.raises(ValueError, match="changed"):
        target.package(root, dst)
    assert not dst.exists()
    (objects / h).write_bytes(obj)
    (objects / key("unneeded")).write_text("unused")
    rec = target.package(root, dst)
    assert (
        sha(dst) == rec["sha256"]
        and dst.with_suffix(".tar.sha256").read_text() == f"{rec['sha256']}  one.tar\n"
    )
    with tarfile.open(dst) as t:
        assert t.extractfile("objects/sha256/" + h).read() == obj
        assert not any("private" in f or key("unneeded") in f for f in t.getnames())
    assert target.package(root, tmp_path / "two.tar")["sha256"] == rec["sha256"]
    before = dst.stat()
    assert target.package(root, dst) == rec and dst.stat().st_ino == before.st_ino
    side = dst.with_suffix(".tar.sha256")
    side.unlink()
    assert target.package(root, dst) == rec and side.read_text() == f"{rec['sha256']}  one.tar\n"
    side.write_text("replaced checksum")
    with pytest.raises(ValueError, match="different existing archive checksum"):
        target.package(root, dst)
    side.unlink()
    with dst.open("r+b") as f:
        f.seek(-1, 2)
        f.write(b"X")
    with pytest.raises(ValueError, match="truncated or extended"):
        target.package(root, dst)
    assert not side.exists()
    put(root / target.RUN / "manifest.json", {"release": sha(rel / "release.json"), "extra": 1})
    with pytest.raises(ValueError, match="different or damaged|payload changed"):
        target.package(root, tmp_path / "two.tar")


def test_stage_admits_complete_window_only_and_cleans_failed_rank(tmp_path, monkeypatch):
    import r3_window_worker as worker
    from copy import deepcopy

    run = tmp_path / "run"
    stage = tmp_path / "stage"
    stage.mkdir()
    base = tmp_path / "frozen"
    spec = {"cloud_runtime": {"torch": "2.10.0"}, "cases": {}, "tasks": {"task0": {"seed": 2026112001}}}
    b = key("b")
    mid = "model"
    data = {"models": {mid: {"binding": b}}, "endpoints": {}, "warm_starts": {}}
    c = {"threads": 4, "kind": "development", "batch": 4, "ranks": 2, "task": "task0"}
    spec["cases"] = {"s0-g4r2": c, "s0-prefix": {**c, "kind": "prefix", "batch": 2, "ranks": 1}}
    put(base / "specs" / (b + ".json"), spec)
    rows = []
    originals = {}
    acks = {}
    for mode, limit, case in [
        ("prefix", target.MI, "s0-prefix"),
        ("screen", SCREEN, "s0-g4r2"),
        ("anchor", target.ANCHOR, "s0-g4r2"),
    ]:
        n = spec["cases"][case]["ranks"]
        batch = spec["cases"][case]["batch"]
        job = dict(
            id=mode, mode=mode, model=mid, binding=b, case=case, batch=batch, ranks=n, threads_per_rank=4
        )
        rows.append(job)
        rec = dict(plan=key("plan"), tokens=limit, case=case, coverage=key("cov"), ranks=[])
        parts = []
        for i in range(n):
            body = f"{mode} rank {i}".encode()
            h = hashlib.sha256(body).hexdigest()
            p = Path("objects") / h
            path = run / p
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(body)
            rec["ranks"].append(
                dict(tokens=limit, generation=1, task_id="task0", coverage=rec["coverage"], sha256=h)
            )
            parts.append(dict(rank=i, sha256=h, path=p.as_posix(), size=len(body)))
        m = dict(
            site="local-window-npu",
            runtime=spec["cloud_runtime"],
            train_seconds=1.0,
            train_tps=100.0,
            rank_usage=[dict(rank=i, chip=i) for i in range(n)],
            peak_ram_mib_per_rank=50,
            peak_hbm_mib_per_rank=70,
        )
        val = dict(
            mode=mode,
            release=target.V5,
            plan=rec["plan"],
            model=mid,
            case=case,
            binding=b,
            run_generation=1,
            batch=batch,
            ranks=n,
            tokens=limit,
            records={"resume.json": rec},
            measurements=m,
            endpoint={"checkpoints": rec["ranks"]},
            checkpoints=parts,
        )
        if mode == "anchor":
            val["screen_ancestry"] = dict(
                plan=rec["plan"],
                case=case,
                tokens=SCREEN,
                coverage=rec["coverage"],
                states=[key("a"), key("b")],
            )
        originals[mode] = val
        p = run / "jobs" / mode / "result.json"
        put(p, val)
        acks[mode] = dict(state="accepted", result_sha256=sha(p), generation=1, devices=list(range(n)))
    put(run / "controller.json", {"tasks": acks})
    put(run / "window.json", {"tasks": rows})
    for mode in ("screen", "anchor"):
        put(
            run / "attempts" / mode / "g1/coverage.json",
            {
                "ranks": {
                    str(i): dict(
                        physical_chip=i,
                        samples=2,
                        clean=1,
                        unknown=int(mode == "screen"),
                        interference=int(mode == "anchor"),
                        peak_hbm_bytes=2**20 * 93,
                    )
                    for i in (0, 1)
                }
            },
        )
    monkeypatch.setattr(
        worker,
        "validate_result",
        lambda run, job, src, check_bodies: read(run / "jobs" / job["id"] / "result.json"),
    )
    first = deepcopy(data)
    bodies, report, obs = target.stage_evidence(stage, base, first, {}, run, None)
    assert len(bodies) == 3 and len(obs) == 3
    assert (
        len(first["endpoints"][b]) == 1
        and first["warm_starts"][b + "/s0-g4r2"]["resume"]["tokens"] == target.ANCHOR
    )
    assert {r["task"]: r["status"] for r in report["tasks"]} == {
        "anchor": "admitted",
        "prefix": "admitted",
        "screen": "engineering_only",
    }
    profiles = target.profiles(obs)["profiles"]
    assert set(profiles) == {"model/2/1/4/prefix", "model/4/2/4/arm"}
    assert profiles["model/2/1/4/prefix"]["train_tps"] is None
    assert profiles["model/4/2/4/arm"]["rate_results"] == [sha(run / "jobs/screen/result.json")]
    assert profiles["model/4/2/4/arm"]["hbm_mib"] == 93
    screen_obs = next(entry for entry in obs if entry["mode"] == "screen")
    screen_obs["placement"]["earlier_generations"] = {"1": {"ranks": {"0": {"peak_hbm_bytes": 110 * 2**20}}}}
    assert target.profiles(obs)["profiles"]["model/4/2/4/arm"]["hbm_mib"] == 110
    (run / originals["anchor"]["checkpoints"][1]["path"]).unlink()
    acks["prefix"].update(state="failed", reason="out of memory", rank_failures=[dict(rank=0, device=0)])
    put(run / "controller.json", {"tasks": acks})
    bodies, report, _ = target.stage_evidence(stage, base, data, {}, run, None)
    assert not bodies and not data["endpoints"] and not data["warm_starts"]
    assert {r["task"]: r["status"] for r in report["tasks"]} == {
        "anchor": "fallback",
        "prefix": "failed",
        "screen": "engineering_only",
    }
    failed = next(row for row in report["tasks"] if row["task"] == "prefix")
    assert failed["generation"] == 1 and failed["controller_state"] == "failed"
    assert failed["reason"] == "out of memory" and failed["rank_failures"] == [dict(rank=0, device=0)]
    (run / "jobs/screen/result.json").unlink()
    acks.pop("prefix")
    put(run / "controller.json", {"tasks": acks})
    _, report, obs = target.stage_evidence(stage, base, data, {}, run, None)
    rows = {r["task"]: r for r in report["tasks"]}
    assert not obs and "no result" in rows["screen"]["reason"] and rows["screen"]["status"] == "fallback"
    assert rows["prefix"]["status"] == "unfinished" and rows["prefix"]["controller_state"] == "unstarted"


def test_review_retains_failed_generation_and_counts_only_selected_work(tmp_path):
    import r3_window_cli as cli

    job = dict(id="screen", model="model", ranks=2, seed=10)
    area = tmp_path / "attempts/screen/g1"
    put(area / "attempt.json", dict(generation=1, devices=[2, 6]))
    put(area / "stop.json", dict(at=9, reason="rank failure"))
    for rank in (0, 1):
        put(area / f"runq-{rank}.json", dict(state="failed", rc=1))
        (area / f"rank-{rank}.log").write_text("Ipc open notify failed, retCode=0x7020004\n")
    history = target.failure_history(tmp_path, job, dict(generation=2))
    assert len(history) == 1 and history[0]["reason"] == "HCCL IPC notification failed"
    assert history[0]["ranks"][0]["log"] == "attempts/screen/g1/rank-0.log"
    raw = dict(selection_seconds=1, selection_tokens=64, train_tokens=32, train_tps=5, rank_usage=[])
    obs = dict(task="screen", model="model", batch=4, ranks=2, threads=4, mode="screen",
               measurement=raw, placement=dict(status="unverified", reason="continued"))
    put(tmp_path / "window-measurements.json", dict(
        observations=[obs], profiles={"model/4/2/4/arm": dict(hbm_mib=80, ram_mib=20)},
        reservation_floors={"model/4/2": dict(hbm_mib=64, ram_mib=30)}))
    put(tmp_path / "result.json", dict(endpoint=dict(nll=3)))
    put(tmp_path / "window-plan.json", dict(tasks=[job, dict(job, id="other"), dict(job, id="extra")]))
    done = dict(task="screen", controller_state="accepted", mode="screen", ranks=2, status="engineering_only",
                selected=True, source_result="result.json", sha256="x", failed_attempts=history)
    put(tmp_path / "window-handoff.json", dict(tasks=[
        done, dict(task="other", mode="screen", ranks=2, selected=True, controller_state="unstarted", status="unfinished"),
        dict(task="extra", mode="anchor", ranks=4, selected=False, controller_state="unstarted", status="unfinished",
             admission=dict(reason="optional work order disabled"))]))
    review = cli.review_catalog(tmp_path, details=True)
    assert review["selected"] == 2 and review["selected_states"] == dict(accepted=1, pending=1)
    assert review["by_ranks"]["2"] == dict(selected=2, measured=1, sampled_exclusive=0)
    assert review["failed_attempts"][0]["current"] == "accepted"
    assert review["local_screen_arms_by_model_seed"]["model"]["10"] == dict(accepted=1, planned=2)
    measurement = review["measurements"][0]
    assert measurement["request_mib_per_rank"] == dict(hbm_mib=80, ram_mib=30)
    assert measurement["local_selection_nll"] == 3 and not measurement["timing_eligible"]
    assert len(review["resource_requests_above_window_floor"]) == 1
    assert "measurements" not in cli.review_catalog(tmp_path, details=False)


def test_tool_refresh_preserves_frozen_inputs_and_recovers_partial_publication(tmp_path, monkeypatch):
    import prepare_r3_window as prepare

    repo = tmp_path / "repo"
    root = tmp_path / "kit"
    source = repo / "scripts/r3_window_cli.py"
    guide = repo / "docs/r3-local-window.md"
    source.parent.mkdir(parents=True)
    guide.parent.mkdir(parents=True)
    source.write_text("new toolkit")
    guide.write_text("see (r3-target-window.md)")
    monkeypatch.setattr(prepare, "REPO", repo)
    files = {}
    for name in ("software/scripts/r3_window_cli.py", "README.md", "window.json", "tasks.csv"):
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("original")
        files[name] = sha(path)
    put(root / "kit.json", dict(schema="tide-window-kit/v1", files=files))
    (root / "software/scripts/r3_window_cli.py").write_text("new toolkit")
    updated = prepare.update_tools(root)
    assert set(updated["updated"]) == {"README.md", "software/scripts/r3_window_cli.py"}
    assert (root / "README.md").read_text() == "see (software/docs/r3-target-window.md)"
    assert prepare.update_tools(root)["updated"] == []
    assert sha(root / "window.json") == files["window.json"]
    (root / "tasks.csv").write_text("edited")
    with pytest.raises(ValueError, match="frozen input"):
        prepare.update_tools(root)
