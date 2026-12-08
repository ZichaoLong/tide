"""CPU-only mixed-release elections, four-rank screens, fallback and detached scientific counts."""

from copy import deepcopy
import hashlib
from pathlib import Path
import sys
import tarfile
import time
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from r3_efs import k1_trial as k1, sites
from r3_efs.assets import read, sha
from r3_efs.ledger import bind, key, wire
from r3_efs.oom_review import OomReviews
from r3_efs.offline import merge_results
from tide_calibration_plan import SCREEN, MI, FORMAL, FOLLOW
from tide_efs_results import export, collect
from test_r3_efs_exchange import fixture_release, setup_site, bind_fixture_split, accept, confirm
from test_r3_capacity_evidence import make_oom, PROFILE


def kit(tmp, patch):
    rel, owners, manifest = fixture_release(tmp, full=True, version="v6")
    model = "tide-1"
    study = read(rel / "study.json")
    row = study["models"][model]
    spec = read(rel / "specs" / (row["binding"] + ".json"))
    spec.update(original_batch=4, candidates=[[8, 2], [32, 4]], parents={})
    old_cases, spec["cases"] = spec["cases"], {}
    catalog = read(rel / "release.json")

    def save(name, value):
        path = rel / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(wire(value))
        catalog["files"][name] = dict(size=path.stat().st_size, sha256=sha(path))
        return sha(path)

    names = {}
    for tag in ("old", "new"):
        h = key(tag)
        ident = dict(source_files={"file": h})
        source = hashlib.sha256(wire(ident).strip()).hexdigest()
        base_sha = save(
            "payload/bases/" + source + "/base.json",
            dict(identity=source, files={"file": dict(sha256=h, size=1)}, paths={"file": "file"}),
        )
        names[tag] = source
        if tag == "old":
            spec.update(source=source, source_manifest=base_sha)
            for task_id, t in spec["tasks"].items():
                t.update(id=task_id, source_identity=ident)
    for i, seed in enumerate(spec["seed_order"]):
        old = old_cases[f"s{i}-g2r1"]
        if i < 2:
            old["parent"].update(
                task_id=old["task"], tokens=MI, path="objects/" + old["parent"]["sha256"] + ".pt"
            )
            spec["parents"][str(seed)] = old["parent"]
        for b, r in ((4, 1), (8, 2), (32, 4)):
            spec["cases"][f"s{i}-g{b}r{r}"] = {**old, "batch": b, "ranks": r}
    spec["cases"]["s2-prefix"] = {**old_cases["s2-prefix"], "batch": 4}
    old = k1.digest(spec)
    save("specs/" + old + ".json", spec)
    row.update(binding=old, source=names["old"], parents=spec["parents"], candidates=spec["candidates"])
    save("study.json", study)
    (rel / "release.json").write_bytes(wire(catalog))
    manifest["release"] = sha(rel / "release.json")
    bind_fixture_split(patch, manifest, study["models"]["tide-0"]["binding"])
    for attr, value in dict(
        MODEL=model,
        BASE=manifest["release"],
        OLD=old,
        PRODUCER=names["old"],
        SOURCE=names["new"],
        PREFIX=f"seg/{old}/s2-prefix@{MI}",
    ).items():
        patch.setattr(k1, attr, value)
    return rel, owners, manifest


def site(tmp, release, role=sites.TARGET):
    ctl = setup_site(tmp / role, *release, role)
    ctl.exchange.activate_field_split(write=True)
    ctl.exchange.activate_independent(write=True)
    ctl.execution_policy = SimpleNamespace(rows={})
    allocation = dict(
        release=release[2]["release"],
        name="fixture-instance",
        runtime=PROFILE["runtime"],
        image_digest=PROFILE["image_digest"],
        device_runtime={"program_revision": "005"},
    )
    bind(ctl.results / "sessions/instance/allocation.json", allocation)
    ctl.oom_reviews = OomReviews(ctl, tmp / role / "checkpoints")
    return ctl


def activate(ctl):
    k1.enroll(ctl, ctl.directory.parent / "checkpoints")
    t = ctl.trial = ctl.ledger.trial = k1.Trial(ctl.release, ctl.directory, ctl.results, ctl.models)
    t.apply(ctl)
    return t


def measured(product, claim):
    ep = product["endpoint"]
    product["first_updates"] = [
        dict(
            rank=i,
            chip=i,
            from_tokens=MI,
            tokens=MI + 4096,
            steps=ep["steps"] - 31,
            plan=ep["plan"],
            case=ep["case"],
            parent=ep["parent"],
            seed=ep["seed"],
            allocation="fixture-instance",
            generation=claim.generation,
            loss=3.0,
            grad_norm=0.1,
        )
        for i in range(4)
    ]
    ex = product["execution"]
    from r3_efs.dispatch import hardware_class
    from r3_efs.hbm import identity

    recipe = dict(binding=claim.task.split("/")[1], model=k1.MODEL, batch=32, ranks=4, path="training")
    hardware = hardware_class(PROFILE)
    ex["runq"].update(
        key=claim.token, state="completed", id=77, placements=[dict(physical=i) for i in range(4)]
    )
    for row in ex["runq"]["rank_observations"]:
        row.update(peak_hbm_bytes=1400, job=77)
    ex.update(
        capacity_profile=PROFILE,
        target_hbm=dict(
            qualified=True,
            recipe=recipe,
            hardware=hardware,
            key=identity([hardware, recipe]),
            task=claim.task,
            generation=claim.generation,
            ranks=[
                dict(
                    rank=i, physical=i, clean=True, allocated_bytes=999, reserved_bytes=1111, driver_bytes=1400
                )
                for i in range(4)
            ],
        ),
    )


def test_first_probe_then_six_same_source_and_disconnected_final(tmp_path, monkeypatch):
    release = kit(tmp_path, monkeypatch)
    target = site(tmp_path, release)
    old = site(tmp_path, release)
    m = k1.MODEL
    work = next(w for w in old.ready({m}) if w["case"] == "s1-g32r4")
    c, _ = old.exchange.acquire(work, lambda _: None)
    old.ledger.decide(c, "blocked", reason="legacy rank failed")
    tr = activate(target)
    ready = target.ready()
    assert ready[0]["k1_probe"] and [w["name"] for w in ready if w["model"] == m] == [tr.probe]
    w = ready[0]
    c, _ = target.exchange.acquire(w, lambda _: None)
    assert old.ledger.inspect(tr.probe)[2] is None
    assert target.exchange.acquire(w, lambda _: None) is None
    target.ledger.decide(c, "released", reason="interrupted")
    accept(target, m, "s0-g32r4", SCREEN, decorate=measured)
    remain = target.ready({m})
    assert sum(w["limit"] == SCREEN for w in remain) == 5
    assert {w["binding"] for w in remain} == {tr.binding}
    assert not old.ready({m})[0].get("k1_probe") and not old.decisions.get(tr.binding)
    # A legacy controller can independently finish and decide after enrollment.
    for x in (old, target):
        for limit in (SCREEN, FOLLOW):
            for i in (0, 1):
                for b, r in ((4, 1), (8, 2), (32, 4)):
                    if x == target and (limit, i, b) == (SCREEN, 0, 32):
                        continue
                    if x == old and (limit, i, b) == (SCREEN, 1, 32):
                        old.ledger.retry_blocked(work["name"], 1)
                    accept(x, m, f"s{i}-g{b}r{r}", limit)
            x.ready({m})
    target.ready()
    assert old.models[m]["binding"] == k1.OLD and target.decisions.keys().isdisjoint({k1.OLD})
    assert tr.summary(target)["legacy_recipe_sha256"]
    obsolete = old.ready({m})[0]
    stale, _ = old.exchange.acquire(obsolete, lambda _: None)
    old.ledger.decide(stale, "blocked", reason="simulated failure on the old formal chain")
    target.refresh()
    assert stale.task not in target.blocked
    accept(target, m, "s2-prefix", MI)
    d = target.decisions[tr.binding]
    accept(target, m, f"s2-g{d['batch']}r{d['ranks']}", FORMAL)
    from test_r3_rolling_confirmations import evaluate_one
    import test_r3_efs_exchange as fixture
    early = site(tmp_path, release)
    early.ledger.owner = "k1-confirm-008"
    early.rolling_confirmations = True
    activate(early)
    held, = early.ready({m})
    assert not early.seal and held["model_seal"]["entry"]["binding"] == tr.binding
    evaluate_one(fixture, early, held, 8)
    for mid in sorted(set(release[1]) - {"tide-0", m}):
        accept(target, mid, "s2-g2r1", FORMAL)
    assert len(target.ready()) == 464 and m in target.confirmed
    assert (target.results / "k1-005/site-cohort.json").is_file() and not (
        target.results / "site-cohort.json"
    ).exists()
    for mid in set(target.exchange.scope["models"]) - {m}:
        confirm(target, mid)
    target.ready()
    assert target.finish()
    local = site(tmp_path, release, sites.LOCAL)
    for limit in (SCREEN, FOLLOW):
        for i in (0, 1):
            for b in (2, 4):
                accept(local, "tide-0", f"s{i}-g{b}r1", limit)
        local.ready()
    accept(local, "tide-0", "s2-prefix", MI)
    accept(local, "tide-0", "s2-g4r1", FORMAL)
    local.ready()
    confirm(local, "tide-0")
    local.ready()
    assert local.finish()
    files = []
    for ctl in (local, target):
        run = ctl.directory.parent
        path = tmp_path / (ctl.exchange.site + ".tar.gz")
        exp = export(
            run, ctl.release, ctl.directory, run / "checkpoints", ctl.results, path, require_site_final=True
        )
        assert exp["status"] == "site_final"
        if ctl is target:
            assert exp["model_sealed_confirmations"] == 1
        files.append(path)
    for order, i in ((files, 1), (files[::-1], 2)):
        out = tmp_path / f"merged-{i}.json"
        joined = merge_results(order, out, collect)
        assert (joined["new_b"], joined["confirmations"], joined["confirmed_relations"]) == (466, 466, 1032)
        assert read(out)["models"][m]["binding"] == tr.binding
    detached = tmp_path / "detached"
    with tarfile.open(files[1]) as t:
        t.extractall(detached, filter="data")
    probe_file = next((detached / "state" / k1.SPACE / "tasks" / key(tr.probe)).glob("2/decision.json"))
    decision = read(probe_file)
    decision["product"]["first_updates"][0]["from_tokens"] = 0
    probe_file.write_bytes(wire(decision))
    with pytest.raises(ValueError):
        collect(
            None,
            detached / "run",
            detached / "release",
            detached / "state",
            None,
            detached / "results",
            detached=detached,
        )


def test_oom_requires_live_eligible_classes_and_no_active_generation(tmp_path, monkeypatch):
    release = kit(tmp_path, monkeypatch)
    ctl = site(tmp_path, release)
    tr = activate(ctl)
    work = ctl.ready({k1.MODEL})[0]
    claim, _ = ctl.exchange.acquire(work, lambda _: None)
    _, raw = make_oom(tmp_path / "rank", dict(work, chip_mode="exclusive"), claim, k1.BASE)
    ctl.ledger.decide(claim, "retry", capacity_oom=raw)
    ctl.refresh(review_oom=True)
    assert tr.revised
    path = ctl.results / "sessions/host/status.json"
    path.parent.mkdir(parents=True)
    rec = dict(state="running", at=time.time(), k1_eligible=True, chip_profiles=[PROFILE] * 4)
    other = path.parents[1] / "peer/status.json"
    other.parent.mkdir()
    path.write_bytes(wire(rec))
    other.write_bytes(wire({**rec, "chip_profiles": [{**PROFILE, "chip_model": "other"}] * 4}))
    ctl.refresh(review_oom=True)
    assert tr.revised
    next_claim, _ = ctl.exchange.acquire(work, lambda _: None)
    other.unlink()
    ctl.refresh(review_oom=True)
    assert tr.revised
    ctl.ledger.decide(
        next_claim,
        "retry",
        capacity_oom=make_oom(tmp_path / "other-rank", dict(work, chip_mode="exclusive"), next_claim, k1.BASE)[
            1
        ],
    )
    ctl.refresh(review_oom=True)
    assert tr.fallback and ctl.models[k1.MODEL]["binding"] == k1.OLD
    report = tr.report(ctl, tmp_path / "checkpoints")
    assert "第 1 代独占显存不足" in report and "当时空闲" in report
    assert ctl.exchange.acquire(work, lambda _: None) is None
    ready = ctl.ready({k1.MODEL})
    assert all(w["world"] <= 2 for w in ready)
    for limit in (SCREEN, FOLLOW):
        for i in (0, 1):
            for b, r in ((4, 1), (8, 2)):
                accept(ctl, k1.MODEL, f"s{i}-g{b}r{r}", limit)
        ctl.ready({k1.MODEL})
    assert ctl.decisions[k1.OLD]["batch"] == 8
    refresh = site(tmp_path, release)
    assert activate(refresh).fallback == tr.fallback
    assert refresh.ready({k1.MODEL})[0]["world"] <= 2
    root = ctl.directory.parent
    exp = tmp_path / "fallback.tar.gz"
    export(root, ctl.release, ctl.directory, root / "checkpoints", ctl.results, exp)
    dst = tmp_path / "audit"
    with tarfile.open(exp) as a:
        a.extractall(dst, filter="data")
    value = collect(None, dst / "run", dst / "release", dst / "state", None, dst / "results", detached=dst)
    assert value["k1_trial"]["fallback_sha256"] == k1.digest(tr.fallback) and not value["blocked"]


def test_formal_parent_and_enrollment_authority(tmp_path, monkeypatch):
    release = kit(tmp_path, monkeypatch)
    ctl = site(tmp_path, release)
    m = k1.MODEL
    name = accept(ctl, m, "s2-prefix", MI)
    d = ctl.ledger.inspect(name)[1]
    # Pin a real test byte string at its matching digest in the retained target object store.
    p = d["product"]
    rank = p["endpoint"]["checkpoints"][0]
    body = b"formal seed only"
    h = hashlib.sha256(body).hexdigest()
    for part in (rank, p["records"]["prefix.json"]["checkpoint"], p["records"]["resume.json"]["ranks"][0]):
        part["sha256"] = h
    (ctl.ledger.files(name, 1) / "decision.json").write_bytes(wire(d))
    obj = ctl.directory.parent / "checkpoints/objects" / h
    obj.parent.mkdir(parents=True)
    obj.write_bytes(body)
    tr = activate(ctl)
    assert tr.enrollment["formal_parent"]["parent"]["sha256"] == h
    assert "s2-prefix" not in tr.spec["cases"] and tr.spec["cases"]["s2-g32r4"]["parent"]["sha256"] == h
    snapshot = deepcopy(tr.enrollment)
    other = site(tmp_path / "other", release)
    choice = dict(model=m, model_binding=k1.OLD)
    bind(other.directory / "decisions" / (k1.OLD + ".json"), choice)
    assert not activate(other).private
    assert k1.enroll(ctl, ctl.directory.parent / "checkpoints") == snapshot


def test_probe_placement_and_loss_of_measurement(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "pilotlab"))
    from r3_efs.node import classify_failure
    from r3_efs.dispatch import offer, missing_inputs
    from r3_efs.execution import Execution
    from r3_efs.ledger import Claim

    release = kit(tmp_path, monkeypatch)
    ctl = site(tmp_path, release)
    trial = activate(ctl)
    (first,) = ctl.ready({k1.MODEL})
    w = {**first, "site": sites.TARGET, "chip_mode": "exclusive", "share_width": 1, "estimated_seconds": 4800}
    for width in (1, 2, 4, 8):
        report = dict(
            capacity=dict(threads=100, memory_headroom=2**40),
            cards={
                str(i): dict(
                    health="OK",
                    process_table_observed=True,
                    chips={str(i): dict(health="OK", total=64 * 2**30, used=0, processes=[])},
                )
                for i in range(width)
            },
        )
        group, reason = offer(w, report, {}, {})
        if width < 4:
            assert group is None and reason == "instance_chip_count"
        else:
            assert reason == "ready" and len({p["physical"] for p in group}) == 4
    claim = Claim(trial.probe, 1, "instance")
    folder = tmp_path / "fault"
    queue, raw = make_oom(folder, w, claim, k1.BASE)
    assert raw
    eng = SimpleNamespace(folder=lambda c: folder, study=ctl)
    assert classify_failure(eng, w, claim, queue, k1.BASE, "rank failed")[0] == "capacity_oom"
    queue["rank_observations"][0]["external_seen"] = 1
    assert classify_failure(eng, w, claim, queue, k1.BASE, "rank failed")[0] == "contention"
    queue["rank_observations"] = []
    assert classify_failure(eng, w, claim, queue, k1.BASE, "rank failed")[0] == "contention"
    (folder / "rank-0.log").unlink()
    assert (
        classify_failure(eng, w, claim, queue, k1.BASE, "missing first-update probe measurements")[0]
        == "contention"
    )
    assert classify_failure(eng, w, claim, queue, k1.BASE, "different exception")[0] == "failure"
    partial = dict(record=dict(tokens=SCREEN, ranks=[dict(sha256=key("partial rank state"))]))
    assert Execution.segment_resume(eng, w, partial) is None
    owned, _ = ctl.exchange.acquire(w, lambda _: None)
    ctl.ledger.decide(owned, "released", recovery=partial, reason="interrupted first screen")
    ctl.refresh()
    assert read(ctl.ledger.files(w["name"], 1) / "decision.json")["recovery"] == partial
    assert ctl.ledger.inspect(w["name"])[1]["recovery"] is None
    parent = trial.spec["cases"][w["case"]]["parent"]["sha256"]
    assert missing_inputs(ctl, w, tmp_path, tmp_path) == [parent]
    (tmp_path / parent).touch()
    assert not missing_inputs(ctl, w, tmp_path, tmp_path)
    assert not trial.fallback
