"""Cooperating target clients, new hardware and policy changes around an actual allocator receipt."""

import time
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from r3_efs.assets import read, sha
from r3_efs.ledger import Ledger, bind, publish, wire
from r3_efs.study import Study
from tide_calibration_plan import SCREEN
from test_r3_capacity_evidence import PROFILE, make_oom
from test_r3_efs_exchange import NPU_SITE, accept, fixture_release, hashed, setup_site


def clients(tmp_path, *, smaller=True):
    src, owners, manifest = fixture_release(tmp_path, version="v6")
    data = read(src / "study.json")
    model = data["models"]["tide-0"]
    spec = read(src / "specs" / (model["binding"] + ".json"))
    if not smaller:
        spec["candidates"] = []
    spec["candidates"].append([64, 4])
    for seed in range(3):
        spec["cases"][f"s{seed}-g64r4"] = dict(spec["cases"][f"s{seed}-g4r1"], ranks=4, batch=64)
    model.update(binding=hashed(spec), candidates=spec["candidates"])
    bind(src / "specs" / (model["binding"] + ".json"), spec)
    data["capacity_watch"] = [dict(model="tide-0", ranks=ranks, batch=batch) for batch, ranks in spec["candidates"]]
    (src / "study.json").write_bytes(wire(data))
    release = read(src / "release.json")
    for path in (src / "study.json", src / "specs" / (model["binding"] + ".json")):
        release["files"][str(path.relative_to(src))] = dict(sha256=sha(path), size=path.stat().st_size)
    (src / "release.json").write_bytes(wire(release))
    manifest["release"] = hashed(release)
    root = tmp_path / "run"
    first = setup_site(root, src, owners, manifest, NPU_SITE)
    second = Study(src, first.directory, first.results, Ledger(first.directory, "another-instance"))
    second.attach_sites(NPU_SITE, owners)
    for ctl in (first, second):
        ctl.representatives.discard("tide-0")
    return first, second, manifest["release"]


def targets(ctl):
    return {w["case"]: w for w in ctl.ready({"tide-0"})}


def advertise(ctl, name, profiles):
    folder = ctl.results / "sessions" / name
    publish(folder / "status.json", dict(state="running", at=time.time(), healthy_chips=len(profiles),
                                       chip_profiles=profiles), replace=True)


def test_fenced_probe_is_shared_and_reopened_only_for_capable_hardware_before_selection(tmp_path, monkeypatch):
    from types import SimpleNamespace
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "pilotlab"))
    from r3_efs.node import classify_failure, fail_attempt

    first, peer, release = clients(tmp_path)
    work = targets(first)
    assert "s0-g64r4" in work and "s1-g64r4" not in work
    observed = {w["case"]: w for w in first.ready({"tide-0"}, include_capacity_waits=True)}
    assert observed["s1-g64r4"]["capacity_predecessor"] == work["s0-g64r4"]["name"]
    assert observed["s1-g64r4"]["capacity_watch"]
    w = dict(work["s0-g64r4"], chip_mode="exclusive")
    old, _ = first.exchange.acquire(w, lambda _: None)
    assert not peer.exchange.acquire(w, lambda _: None)
    clock = [0]
    peer.ledger.clock = lambda: clock[0]
    peer.ledger.observed.clear()
    assert not peer.exchange.acquire(w, lambda _: None)
    clock[0] += peer.ledger.lease + 1
    new, previous = peer.exchange.acquire(w, lambda _: {"checkpoint": "rank-set"})
    assert previous["status"] == "fenced" and previous["recovery"] == {"checkpoint": "rank-set"}
    assert not first.ledger.decide(old, "completed", product={"stale": True})
    folder = tmp_path / "attempt" / new.token
    queue, raw = make_oom(folder, w, new, release)
    engine = SimpleNamespace(study=peer, folder=lambda _: folder, recovery=lambda _: None)
    disposition, reason, cap = classify_failure(engine, w, new, queue, release, "worker failed")
    assert cap == raw and disposition == "capacity_oom"
    shared = {**queue, "rank_observations": [{**r, "external_seen": 1} for r in queue["rank_observations"]]}
    assert classify_failure(engine, w, new, shared, release, "worker failed")[0] == "contention"
    fail_attempt(engine, peer.ledger, new, previous["recovery"], 0, reason, disposition=disposition, capacity=cap)
    advertise(peer, "small", [PROFILE] * 4)
    advertise(peer, "four-single-instances-do-not-make-a-group", [dict(PROFILE, total_mib=98304)])
    assert "s0-g64r4" not in targets(first)
    large = dict(PROFILE, total_mib=98304, available_mib=92160)
    advertise(peer, "large", [large] * 4)
    assert "s0-g64r4" in targets(peer)
    assert "s1-g64r4" not in targets(peer)
    assert peer.capacity_placement(w, dict(enumerate([PROFILE] * 4)))[1] == "capacity_exhausted_on_instance"
    assert peer.capacity_placement(w, dict(enumerate([large] * 4))) == (w, None)
    mixed = [PROFILE] * 4 + [dict(PROFILE, available_mib=62464)] * 4
    requested, reason = peer.capacity_placement(w, dict(enumerate(mixed)))
    assert reason is None and requested["hbm_mib"] == requested["capacity_hbm_floor_mib"] == 62464
    assert peer.capacity_placement(w, dict(enumerate([dict(PROFILE, driver={"version": "another driver"})] * 4))) == (w, None)
    (peer.results / "sessions/large/status.json").unlink()
    for seed in (0, 1):
        if seed:
            assert "s1-g4r1" in targets(peer)
        accept(peer, "tide-0", f"s{seed}-g2r1", SCREEN)
        accept(peer, "tide-0", f"s{seed}-g4r1", SCREEN)
    targets(first)
    recipe = first.decisions[w["binding"]]
    assert (recipe["batch"], recipe["ranks"]) == (4, 1)
    assert recipe["capacity_exclusions"][0]["proof"]["capacity_oom"] == raw
    advertise(peer, "large", [large] * 4)
    assert "s0-g64r4" not in targets(peer) and peer.decisions[w["binding"]] == recipe


def test_max_candidate_width_is_explicit_reversible_and_waits_for_live_owner(tmp_path):
    first, peer, _ = clients(tmp_path)
    work = targets(first)
    risk = work["s0-g64r4"]
    c, _ = first.exchange.acquire(risk, lambda _: None)
    limited = peer.set_strategy("finish", False, [], 2)
    peer.refresh()
    assert peer.capacity_exclusions("tide-0", limited) == []
    assert first.ledger.decide(c, "released", reason="platform stopped")
    assert "s0-g64r4" not in targets(peer)
    assert peer.capacity_by_model["tide-0"] == [dict(batch=64, ranks=4, kind="not_tested",
                                                     limit=SCREEN, proof=limited)]
    peer.set_strategy("finish", False, [])
    assert "s0-g64r4" in targets(first)
    saved = (peer.directory / "strategy.json").read_bytes()
    preview = peer.ready({"tide-0"}, readonly=True, strategy={**peer.strategy(), "max_candidate_ranks": 2})
    assert all(w["world"] <= 2 for w in preview)
    assert (peer.directory / "strategy.json").read_bytes() == saved and "s0-g64r4" in targets(peer)


def test_all_arms_deferred_requires_both_site_baselines_to_freeze_original(tmp_path):
    first, peer, _ = clients(tmp_path, smaller=False)
    peer.set_strategy("finish", False, [], 2)
    ready = targets(first)
    b = first.models["tide-0"]["binding"]
    assert b not in first.decisions and {"s0-g2r1", "s1-g2r1"} <= ready.keys()
    accept(first, "tide-0", "s0-g2r1", SCREEN)
    assert "s1-g2r1" in targets(peer) and b not in peer.decisions
    accept(first, "tide-0", "s1-g2r1", SCREEN)
    targets(peer)
    recipe = peer.decisions[b]
    assert recipe["basis"] == "audited_original_no_feasible_paired_alternative"
    assert peer.exchange.proof.recipe_ready(recipe, peer.endpoints[b])


def test_capacity_evidence_shortage_has_its_own_bounded_review(tmp_path, monkeypatch):
    from types import SimpleNamespace
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "pilotlab"))
    from r3_efs.node import fail_attempt

    ledger = Ledger(tmp_path, "one")
    eng = SimpleNamespace(recovery=lambda _: None)
    for i, status in ((1, "retry"), (2, "blocked")):
        c, _ = ledger.acquire("uncertain", eng.recovery)
        fail_attempt(eng, ledger, c, None, 0, "missing clean rank", disposition="capacity_review")
        previous = ledger.inspect("uncertain")[1]
        assert previous["status"] == status and previous["capacity_review_count"] == i and previous["failures"] == 0
    assert not ledger.capacity_failures
    ledger.retry_blocked("uncertain", 2)
    c, _ = ledger.acquire("uncertain", eng.recovery)
    fail_attempt(eng, ledger, c, None, 0, "another temporary contention", disposition="temporary")
    assert ledger.inspect("uncertain")[1]["status"] == "released" and not ledger.capacity_reviews
    c, _ = ledger.acquire("timed", lambda _: None)
    clean = {"record": {"tokens": 1048576}}
    eng.recovery = lambda _, through=None: {"record": {"tokens": 1064960}} if through is None else None
    fail_attempt(eng, ledger, c, clean, 0, "measured with a peer", disposition="contention", remeasure_after=1048576)
    assert ledger.inspect("timed")[1]["recovery"] == clean
