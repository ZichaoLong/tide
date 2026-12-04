from copy import deepcopy
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tarfile
import time

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
from r3_efs.capacity import FOLLOW, SCREEN, build_target_oom, failure_file, has_target_oom, local_capacity_watch, target_oom, validate_exclusion
from r3_efs.ledger import Claim, Ledger, bind, key, wire
from r3_efs.oom_review import OomReviews
from tide_efs_results import Evidence, NPU_SITE, collect, export, hashed
from test_r3_efs_exchange import accept, confirm, current_revision, fixture_release, setup_site
from tide_calibration_plan import FORMAL, MI

STACK = {"torch": "2.10.0", "torch-npu": "2.10.0", "python": "3.12.2"}
PROFILE = {"chip_model": "Ascend910B", "image_digest": "sha256:" + "d" * 64, "runtime": STACK,
           "available_mib": 61440, "total_mib": 65536}
ERROR = ("torch.OutOfMemoryError: NPU out of memory. Tried to allocate 2.58 GiB "
         "(NPU 0; 61.27 GiB total capacity; 42.31 GiB already allocated; "
         "42.31 GiB current active; 2.03 GiB free; 57.95 GiB reserved in total by PyTorch).")


def make_oom(folder, work, claim, release):
    world = work["world"]
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "rank-0.log").write_text("Traceback (most recent call last):\n  File \"worker.py\", line 7\n" + ERROR + "\n")
    for rank in range(world):
        bind(folder / f"capacity-rank-{rank}.json", dict(rank=rank, card=rank, physical=rank, profile=PROFILE))
    queue = dict(key=claim.token, state="failed", backend="npu", reason="rank 0 exited 1", generation=3, id=99,
                 request=dict(chip_mode="exclusive", hbm=61440 * 2**20, chips=world),
                 placements=[dict(card=i, physical=i) for i in range(world)],
                 rank_observations=[dict(rank=i, physical_chip=i, generation=3, job=99, samples=4,
                                         missing_process_samples=1, external_seen=0, max_queue_peers=0,
                                         peak_hbm_bytes=2**34) for i in range(world)])
    return queue, target_oom(work, claim, folder, queue, PROFILE, release)


def test_capacity_classification_is_device_and_generation_specific(tmp_path):
    binding, release = key("model-source"), key("release")
    work = dict(case="s0-g64r4", world=4, binding=binding, limit=SCREEN, model="m",
                name=f"seg/{binding}/s0-g64r4@{SCREEN}", backend="npu", chip_mode="exclusive")
    claim = Claim(work["name"], 2, "job7")
    queue, raw = make_oom(tmp_path, work, claim, release)
    assert raw and has_target_oom(tmp_path, work["world"])
    rec = dict(**vars(claim), status="retry", capacity_oom=raw)
    exclusion = dict(batch=64, ranks=4, limit=SCREEN, kind="capacity_oom", proof=rec)
    args = dict(release=release, binding=binding, model="m", candidates=[[64, 4], [16, 2]])
    validate_exclusion(exclusion, **args)
    for keyname in ("release", "binding", "model"):
        with pytest.raises(ValueError):
            validate_exclusion(exclusion, **{**args, keyname: key("different")})
    for change in (lambda r: r["profile"].update(available_mib=65536),
                   lambda r: r["rank_starts"][1]["profile"].update(chip_model="other"),
                   lambda r: r["runq"]["rank_observations"][3].update(external_seen=1),
                   lambda r: r["runq"]["rank_observations"][0].update(peak_hbm_bytes=0),
                   lambda r: r["log"].update(text="fake"),
                   lambda r: r["runq"].update(reason="rank 1 exited 1")):
        bad = deepcopy(exclusion)
        change(bad["proof"]["capacity_oom"])
        with pytest.raises(ValueError):
            validate_exclusion(bad, **args)
    queue["rank_observations"][0]["external_seen"] = 1
    assert target_oom(work, claim, tmp_path, queue, PROFILE, release) is None
    (tmp_path / "rank-0.log").write_text("killed: OOMKilled\nRuntimeError: device unavailable\n")
    assert not has_target_oom(tmp_path, work["world"])


def test_policy_deferral_checks_scope_and_two_seed_baseline():
    proof = Evidence.__new__(Evidence)
    b = key("frozen")
    proof.release_hash, proof.capacity_protocol, proof.bindings = key("r"), True, {b: "m"}
    proof.spec = lambda _: dict(original_batch=8, candidates=[[64, 4]], seed_order=[11, 12])
    schedule = dict(mode="finish", fillers=False, prefer_models=[], max_candidate_ranks=2)
    row = dict(batch=64, ranks=4, limit=FOLLOW, kind="not_tested", proof=schedule)
    recipe = dict(batch=8, ranks=1, pairs=[], development_binding=b, calibration_endpoint=None,
                  basis="audited_original_no_feasible_paired_alternative", capacity_exclusions=[row])
    endpoints = {f"s0-g8r1@{SCREEN}": {"efs_timing": [{"site": "target"}]}}
    assert not proof.recipe_ready(recipe, endpoints)
    endpoints[f"s1-g8r1@{SCREEN}"] = {"efs_timing": [{"site": "target"}]}
    assert proof.recipe_ready(recipe, endpoints)
    with pytest.raises(ValueError):
        proof.recipe_ready({**recipe, "capacity_exclusions": []}, endpoints)
    with pytest.raises(ValueError):
        proof.recipe_ready({**recipe, "capacity_exclusions": [{**row, "proof": {**schedule, "max_candidate_ranks": 4}}]},
                           endpoints)
    with pytest.raises(ValueError):
        proof.recipe_ready({**recipe, "capacity_exclusions": [row, row]}, endpoints)


def test_local_hints_preserve_only_observed_exclusive_attempts(tmp_path):
    b = key("model")
    job = dict(mode="screen", case="s0-g4r1", chip_mode="exclusive", id=f"screen-{b[:12]}-s0-g4r1",
               binding=b, model="m", ranks=1, batch=4, hbm_mib_per_rank=61440, seed=18, target_tokens=SCREEN)
    release, image = key("r"), "sha256:" + key("i")
    plan = dict(source_release=release, image_config=image, tasks=[job])
    bind(tmp_path / "window.json", plan)
    digest = hashlib.sha256((tmp_path / "window.json").read_bytes()).hexdigest()
    bind(tmp_path / "window-state.json", dict(plan_sha256=digest, release_sha256=release, image_id=image))
    bind(tmp_path / "jobs" / job["id"] / "identity.json", dict(release=release, work_order=digest))
    folder = tmp_path / "attempts" / job["id"] / "g1"
    bind(folder / "attempt.json", dict(task=job["id"], generation=1, begin_tokens=1048576, devices=[9]))
    bind(folder / "failure.json", dict(reason="out of memory",
         ranks=[dict(first_failed_in_group=True, rank=0, group_rank_exit=1, oom_evidence=ERROR)]))
    bind(folder / "group-rank-exits.json", dict(first_failed_ranks=[0], returncodes=[1]))
    bind(folder / "admission.json", dict(requested_hbm_mib=61440, ranks={"9": dict(observed=True, processes=0,
                                                                                  health="OK", remaining_hbm_mib=61441)}))
    coverage = dict(ranks={"0": dict(clean=2, interference=0, unknown=1, samples=3, physical_chip=9,
                                           peak_hbm_bytes=2**34)})
    (folder / "rank-0.log").write_text("Traceback (most recent call last):\n" + ERROR + "\n")
    bind(folder / "coverage.json", coverage)
    evidence = local_capacity_watch(tmp_path, plan)
    assert len(evidence) == 1 and evidence[0]["attempts"][0]["coverage"] == coverage
    coverage["ranks"]["0"].update(interference=1, unknown=0)
    (folder / "coverage.json").write_bytes(wire(coverage))
    assert local_capacity_watch(tmp_path, plan) == []


@pytest.mark.parametrize("retrospective", [False, True])
def test_return_package_replays_capacity_proof_and_rejects_tampering(tmp_path, retrospective):
    src, owners, manifest = fixture_release(tmp_path, full=True, version="v6")
    # Freeze an actual portable validator into the fixture release.
    catalog = json.loads((src / "release.json").read_bytes())
    for name, file in (("r3_efs/capacity.py", "r3_efs/capacity.py"), ("r3_efs/sites.py", "r3_efs/sites.py"),
                       ("results.py", "tide_efs_results.py")):
        path = src / name
        path.parent.mkdir(parents=True, exist_ok=True)
        data = (SCRIPTS / file).read_bytes()
        path.write_bytes(data)
        catalog["files"][name] = dict(sha256=hashlib.sha256(data).hexdigest(), size=len(data))
    (src / "release.json").write_bytes(wire(catalog))
    manifest["release"] = hashed(catalog)
    root = tmp_path / "target"
    target = setup_site(root, src, owners, manifest, NPU_SITE)
    mid = "tide-0"
    b = target.models[mid]["binding"]
    work = dict(model=mid, kind="segment", case="s0-g4r1", world=1, binding=b, limit=SCREEN,
                name=f"seg/{b}/s0-g4r1@{SCREEN}", backend="npu", chip_mode="exclusive",
                policy_revision=current_revision(target))
    claim, _ = target.exchange.acquire(work, lambda _: None)
    folder = tmp_path / "attempt"
    queue, raw = make_oom(folder, work, claim, manifest["release"])
    decision = dict(**vars(claim), status="retry", recovery=None, product=None, reason="device capacity",
                    failures=0, capacity_oom=raw)
    record = target.ledger.files(claim.task, claim.generation)
    if retrospective:
        original = dict(**vars(claim), status="blocked", recovery=None, product=None,
                        reason="runq rank state ['failed']", failures=2)
        name = failure_file(b, work["case"], claim.generation, 0)
        bind(folder / name, {"trace": raw["log"]["text"]})
        (folder / "rank-0.log").write_text("R3 OutOfMemoryError · " + ERROR)
        raw = build_target_oom(work, claim, folder, queue, PROFILE, manifest["release"], read_worker=True)
        assert raw["log"]["file"] == name
        decision = dict(**vars(claim), status="reviewed", decision_sha256=hashed(original), capacity_oom=raw)
        bind(record / "decision.json", original)
        bind(record / "capacity-review.json", decision)
    else:
        bind(record / "decision.json", decision)
    bind(target.results / "sessions" / claim.owner / "allocation.json", dict(release=manifest["release"],
         image_digest=PROFILE["image_digest"], runtime=STACK))
    for seed in range(2):
        accept(target, mid, f"s{seed}-g2r1", SCREEN)
    recipe = dict(model=mid, batch=2, ranks=1, pairs=[], development_binding=b, model_binding=b,
                  old_formal_sha256=target.spec(b)["formal_sha256"], calibration_endpoint=None,
                  basis="audited_original_no_feasible_paired_alternative",
                  capacity_exclusions=[dict(batch=4, ranks=1, limit=SCREEN, kind="capacity_oom", proof=decision)])
    bind(target.directory / "decisions" / (b + ".json"), recipe)
    output = tmp_path / "snapshot.tar.gz"
    summary = export(root, src, target.directory, root / "checkpoints", target.results, output)
    assert summary["recipes"] == summary["recipes_with_exclusions"] == summary["target_capacity_failures"] == 1
    dest = tmp_path / "return"
    with tarfile.open(output) as tar:
        tar.extractall(dest, filter="data")
    def verify():
        return collect(None, dest / "run", dest / "release", dest / "state", None, dest / "results", detached=dest)
    assert verify()["recipes"] == 1
    candidate = dest / "state/decisions" / (b + ".json")
    edited = deepcopy(recipe)
    edited["capacity_exclusions"][0]["proof"]["reason"] = "invented decision"
    candidate.write_bytes(wire(edited))
    with pytest.raises(ValueError, match="裁决"):
        verify()
    candidate.write_bytes(wire(recipe))
    name = "capacity-review.json" if retrospective else "decision.json"
    decision_file = dest / "state/tasks" / key(claim.task) / "1" / name
    changed = deepcopy(decision)
    changed["capacity_oom"]["log"]["text"] += "different trace"
    decision_file.write_bytes(wire(changed))
    with pytest.raises(ValueError, match="日志|摘要"):
        verify()

    target.ready()
    for model in target.models:
        if model in ("tide-0", "tide-1"):
            accept(target, model, "s2-prefix", MI)
        accept(target, model, "s2-g2r1", FORMAL)
    target.ready()
    assert len(target.seal["models"]) == 466
    for model in target.models:
        confirm(target, model)
    target.refresh()
    assert target.finish()
    final = export(root, src, target.directory, root / "checkpoints", target.results, tmp_path / "final.tar.gz")
    assert (final["status"], final["recipes"], final["confirmations"], final["confirmed_relations"]) == (
        "final", 466, 466, 1032)
    final_return = tmp_path / "final-return"
    with tarfile.open(tmp_path / "final.tar.gz") as tar:
        tar.extractall(final_return, filter="data")
    checked = subprocess.run([sys.executable, "-B", "release/results.py", "--check-dir", ".", "--require-final"],
                             cwd=final_return, env={}, capture_output=True, check=True)
    assert json.loads(checked.stdout)["recipes_with_exclusions"] == 1


@pytest.mark.parametrize("old_state", ["blocked", "retry"])
def test_enrolled_review_preserves_live_peer_and_only_reopens_for_untried_hardware(tmp_path, old_state):
    src, owners, manifest = fixture_release(tmp_path, version="v6")
    root = tmp_path / "target"
    target = setup_site(root, src, owners, manifest, NPU_SITE)
    target.exchange.scope = {"models": list(owners)}
    target.oom_reviews = manager = OomReviews(target, root / "checkpoints")
    b = target.models["tide-0"]["binding"]
    req = manager.enroll("tide-0", "4/1")
    name = f"seg/{b}/s1-g4r1@{SCREEN}"
    work = dict(model="tide-0", case="s1-g4r1", kind="segment", name=name, world=1, binding=b, limit=SCREEN,
                hbm_mib=1, backend="npu", site=NPU_SITE, chip_mode="exclusive")
    claim, _ = target.exchange.acquire(work, lambda _: None)
    ledger = target.ledger
    ledger.decide(claim, old_state, failures=2 if old_state == "blocked" else 1, reason="runq rank state ['failed']",
                  recovery={"record": {"tokens": SCREEN - 1}})
    ledger.inspect(name)  # A running controller may already have read the original retry.
    record = ledger.files(name, 1)
    original = (record / "decision.json").read_bytes()
    folder = root / "checkpoints/attempts" / claim.token
    queue, raw = make_oom(folder, work, claim, manifest["release"])
    bind(folder / "task.json", work)
    bind(folder / "runq-receipt.json", queue)
    bind(folder / failure_file(b, work["case"], 1, 0), {"trace": raw["log"]["text"]})
    (folder / "rank-0.log").write_text("R3 OutOfMemoryError · " + ERROR)
    admission = folder / "capacity-rank-0.json"
    admission.unlink()
    bind(target.results / "sessions" / claim.owner / "allocation.json", dict(release=manifest["release"],
         image_digest=PROFILE["image_digest"], runtime=STACK))
    assert "capacity-rank-0.json" in " ".join(manager.scan(write=True, only=req))
    assert not (record / "capacity-review.json").exists()
    bind(admission, raw["rank_starts"][0])
    target.oom_reviews = manager = OomReviews(target, root / "checkpoints")
    peer_name = name.replace("/s1-", "/s0-")
    peer = Ledger(target.directory, "other")
    for state in ("fenced", "retry"):
        previous, _ = peer.acquire(peer_name, lambda _: None)
        peer.decide(previous, state, reason="lost_owner")
    live, _ = peer.acquire(peer_name, lambda _: None)
    peer.heartbeat()
    assert "在途" in " ".join(manager.scan(write=True, only=req))
    assert (record / "decision.json").read_bytes() == original and not (record / "retry.json").exists()
    assert (record / "capacity-review.json").is_file()
    assert ledger.inspect(peer_name)[2] == vars(live)
    target.refresh()
    target.capacity_sessions = [[PROFILE]]
    assert target.capacity_exclusions("tide-0", {}) == []
    assert target.capacity_placement(work, {"0": PROFILE})[1] == "capacity_exhausted_on_instance"
    peer.decide(live, "released", reason="allocation stopped")
    target.refresh()
    target.capacity_sessions = [[PROFILE]]
    exclusion, = target.capacity_exclusions("tide-0", {})
    assert exclusion["proof"] == json.loads((record / "capacity-review.json").read_bytes())
    assert target.capacity_exclusions("tide-1", {}) == []
    wider = dict(PROFILE, available_mib=PROFILE["available_mib"] + 1024)
    target.capacity_sessions.append([wider])
    assert target.capacity_exclusions("tide-0", {}) == []
    eligible, reason = target.capacity_placement(work, {"0": wider})
    assert reason is None
    if old_state == "blocked":
        assert eligible["reviewed_generation"] == 1
        assert peer.acquire(name, lambda _: None) is None
    ledger.heartbeat()
    got, prior = target.exchange.acquire(eligible, lambda _: None)
    assert got.generation == 2 and (record / "decision.json").read_bytes() == original
    assert prior["recovery"] is None
    assert peer.acquire(name, lambda _: None) is None and peer.inspect(name)[2] == vars(got)
