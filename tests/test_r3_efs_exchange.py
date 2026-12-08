"""Cross-site dispatch, split-brain fences and detached checking, entirely without a device."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
import tarfile
import threading

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
from r3_efs import exchange, sites
from r3_efs.assets import read, sha
from r3_efs.exchange import CPU_SITE, NPU_SITE, packet, write_packet
from r3_efs.ledger import Ledger, bind, key, wire
from r3_efs.policy import DEFAULT, Policy
from r3_efs.study import Study
from tide_calibration_plan import MI, SCREEN, FOLLOW, FORMAL, freeze_rule
from tide_efs import configure
from tide_efs_results import collect, export, hashed, policy_revision


def fixture_release(root, full=False, version="v5", paired_target=False):
    """Only subject-0 has a choice. The three-role control catalog has production cardinality in the full test."""
    src = root / "release"

    def put(rel, obj):
        path = src / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(wire(obj))
        return sha(path)

    subjects = ["tide-" + str(i) for i in range(344 if full else 2)]
    controls = ["control-" + str(i) for i in range(122 if full else 1)]
    records, owners = {}, {}
    base = {"identity": "base", "files": {}}
    base_hash = put("payload/bases/base/base.json", base)
    seeds = [2026112001, 2026112002, 2026112011]
    for num, mid in enumerate(subjects + controls):
        variants = [[4, 1]] if num == 0 else []
        if paired_target and num == 1:
            variants = [[4, 2]]
        tasks, cases = {}, {}
        for j, seed in enumerate(seeds):
            t = f"{mid}-s{j}"
            tasks[t] = dict(seed=seed)
            if j == 2 and num in (0, 1):
                cases["s2-prefix"] = dict(
                    kind="prefix",
                    ranks=1,
                    batch=2,
                    task=t,
                    eval_tokens=16384,
                    target=MI,
                    milestones=[MI],
                    start=0,
                    ram_mib=2,
                    hbm_mib=1,
                    threads=4,
                )
                origin = dict(prefix_case="s2-prefix")
            else:
                origin = dict(parent={"sha256": key(t)}, start=MI)
                if paired_target:
                    origin["parent"]["path"] = f"objects/{key(t)}.pt"
            for batch, world in [[2, 1], *variants]:
                target = FOLLOW if j < 2 else FORMAL
                cases[f"s{j}-g{batch}r{world}"] = dict(
                    kind="development" if j < 2 else "formal",
                    ranks=world,
                    batch=batch,
                    task=t,
                    eval_tokens=16384,
                    target=target,
                    milestones=[SCREEN, FOLLOW] if j < 2 else [FORMAL],
                    ram_mib=2,
                    hbm_mib=1,
                    threads=4,
                    **origin,
                )
        spec = dict(
            model=mid,
            source="base",
            source_manifest=base_hash,
            cases=cases,
            tasks=tasks,
            candidates=variants,
            seed_order=seeds,
            original_batch=2,
            formal_sha256=key(mid),
        )
        b = put("specs/" + hashed(spec) + ".json", spec)
        records[mid] = dict(
            binding=b,
            family="tide" if mid.startswith("tide") else "moe",
            formal=True,
            parents={},
            legacy_hours=1,
            candidates=variants,
        )
        owners[mid] = CPU_SITE if version == "v5" and mid == subjects[0] else NPU_SITE
    catalog = dict(
        models=[{"id": m} for m in controls],
        matches=[
            {"subject_id": m, "control_id": controls[(i * 3 + j) % len(controls)], "kind": kind}
            for i, m in enumerate(subjects)
            for j, kind in enumerate(("dense_total", "dense_active", "moe_joint"))
        ],
    )
    put("campaign/campaign/control-catalog.json", catalog)
    put(
        "campaign/campaign/model-manifest.json",
        dict(subjects=[{"id": m} for m in subjects], models=[{"id": m} for m in records]),
    )
    put("campaign/campaign/stage-a-report.json", dict(status="passed"))
    put("audit/paths.json", {})
    old = {
        subjects[1]: dict(
            task="optional-old-b",
            fingerprint=key("optional-old-b"),
            threads=4,
            hbm_mib=1,
            ram_mib=2,
            backend="npu",
        )
    }
    put(
        "study.json",
        dict(models=records, endpoints={}, completed={}, native=old, paused={}, deadline=None, priority={}),
    )
    put(
        "policy.json",
        dict(
            models={
                m: dict(full_hours=1, remaining_hours=1, native_role=("filler" if version == "v5" else "excluded_original") if m in old else "imported")
                for m in records
            }
        ),
    )
    put("owners.json", owners)
    put("execution-policy.json", DEFAULT)
    put("worker/tide_calibration_products.py", {"fixture": True})
    if version == "v6":
        put("window-handoff.json", {"tasks": [], "source_release": key("v5 base")})
        put("window-measurements.json", {"observations": [], "profiles": {}})
    files = {
        str(p.relative_to(src)): dict(sha256=sha(p), size=p.stat().st_size)
        for p in src.rglob("*")
        if p.is_file()
    }
    h = put("release.json", dict(schema=f"tide-r3-efs/{version}", source_release=key("v5 base"), production="fixture", files=files))
    return src, owners, dict(schema=f"tide-r3-efs-run/{version}", release=h, production="fixture", deadline=None)


def setup_site(root, src, owners, manifest, role):
    paths = {k: root / k for k in ("state", "results", "checkpoints")}
    bind(root / "manifest.json", manifest)
    configure(root, paths, manifest, owners, None)
    ctl = Study(src, paths["state"], paths["results"], Ledger(paths["state"], "instance"))
    ctl.attach_sites(role, owners, initialize=True)
    return ctl


def current_revision(ctl):
    p = ctl.directory / "execution-policy.json"
    return policy_revision(read(p)) if p.is_file() else ctl.exchange.proof.default_policy


def accept(ctl, mid, case, limit, *, decorate=None, claim=None):
    ex = ctl.exchange
    b = ctl.models[mid]["binding"]
    spec = ctl.spec(b)
    c = spec["cases"][case]
    name = f"seg/{b}/{case}@{limit}"
    work = dict(
        kind="segment",
        case=case,
        world=1,
        name=name,
        model=mid,
        ownership_epoch=ex.assignments[mid][1],
        policy_revision=current_revision(ctl),
    )
    work["world"] = c["ranks"]
    if claim is None:
        claim, _ = ex.acquire(work, lambda _: None)
    assert claim.task == name
    seed = spec["tasks"][c["task"]]["seed"]
    backend = "cpu" if ex.site == CPU_SITE else "npu"
    prof = dict(backend=backend, threads=3, requested_threads=3, intraop=3, interop=1, site=ex.site)
    parent = key(mid + "/s2-prefix") if c.get("prefix_case") else (c.get("parent") or {}).get("sha256")
    common = dict(
        case=case,
        plan=ex.proof.plan(b),
        batch=c["batch"],
        world=c["ranks"],
        seed=seed,
        tokens=limit,
        steps=MI // 512 + (limit - MI) // (128 * c["batch"]) if spec.get("k1_trial") else limit // 256,
        parent=parent,
        allocation="fixture-instance",
    )
    selection = dict(
        **common,
        coverage=key(str(seed) + str(limit)),
        stream_rng=key(str(seed)),
        rank=0,
        execution_profile=prof,
    )
    nll = 3.0 if c["batch"] == 2 else 2.95
    selection["selection"] = dict(split="selection", status="completed", tokens=16384, nll=nll)
    rank = dict(
        path="/onsite/immutable-rank.pt",
        sha256=key(f"{mid}/{case}"),
        generation=claim.generation,
        task_id=c["task"],
        tokens=limit,
        coverage=selection["coverage"],
        parameters=key("parameters"),
        state_sha256=key(f"{mid}/{case}/{limit}/state"),
        execution_profile=prof,
    )
    resume = dict(plan=common["plan"], case=case, tokens=limit, coverage=rank["coverage"], ranks=[rank])
    done = dict(**common, rank=0, chip=0 if backend == "npu" else None, execution_profile=prof)
    records = {
        "resume.json": resume,
        f"selection-{limit}.json": selection,
        (f"done-0.json" if limit == c["target"] else f"done-{limit}-0.json"): done,
    }
    ep = {
        k: selection[k]
        for k in (
            "case",
            "plan",
            "batch",
            "world",
            "seed",
            "tokens",
            "steps",
            "parent",
            "coverage",
            "stream_rng",
        )
    }
    ep.update(
        model=mid,
        nll=nll,
        selection_tokens=16384,
        checkpoints=[rank],
        chip_hours=1.0,
        peak_mib=1,
        backend=backend,
        execution_profiles=[prof],
        rate=c["batch"] * 100.0,
    )
    if c["kind"] == "development":
        ep["efs_timing"] = [
            dict(
                site=ex.site,
                begin=limit - MI // 8,
                end=limit,
                measured_to=limit,
                seconds=(MI // 8) / ep["rate"],
            )
        ]
        done["efs_timing"] = ep["efs_timing"][0]
    if c["kind"] == "prefix":
        records["prefix.json"] = dict(plan=common["plan"], tokens=limit, checkpoint=rank)
    launch = dict(
        site=ex.site,
        ownership_epoch=sites.assignment(ex.assignments[mid], case.startswith("s2-"))[1],
        threads=3,
        policy_revision=work["policy_revision"],
        chip_mode="exclusive",
        runq=dict(
            rank_observations=[
                dict(
                    rank=0,
                    physical_chip=0,
                    external_seen=False,
                    max_queue_peers=0,
                    samples=2,
                    missing_process_samples=0,
                )
            ]
        ),
    )
    for i in range(1,c['ranks']):
        part = dict(rank, sha256=key(f'{mid}/{case}/{i}'))
        ep['checkpoints'].append(part)
        resume['ranks'].append(part)
        ep['execution_profiles'].append(prof)
        tag = f'done-{i}.json' if limit == c['target'] else f'done-{limit}-{i}.json'
        records[tag] = dict(done,rank=i,chip=i)
        launch['runq']['rank_observations'].append(dict(launch['runq']['rank_observations'][0],rank=i,physical_chip=i))
        if 'efs_timing' in ep:
            ep['efs_timing'].append(done['efs_timing'])
    product = dict(records=records,endpoint=ep,attempt=claim.token,execution=launch)
    if decorate:
        decorate(product, claim)
    assert ctl.ledger.decide(claim, 'completed', product=product)
    return name


def confirm(ctl, mid, *, legacy_exit=False):
    row = ctl.seal["models"][mid]
    name = "held/" + mid
    revision = current_revision(ctl)
    claim, _ = ctl.exchange.acquire(
        dict(kind="held", world=1, name=name, model=mid, policy_revision=revision), lambda _: None
    )
    ep = ctl.products[row["binding"], row["case"] + "@" + str(FORMAL)]["endpoint"]
    p = dict(
        model=mid,
        seal=hashed(ctl.seal),
        binding=row["binding"],
        plan=ep["plan"],
        seed=ep["seed"],
        coverage=ep["coverage"],
        parent=row["checkpoint_sha256"][0],
        queue_key=claim.token,
        training_tokens=0,
        finite_parameters=True,
        causality=dict(within_tolerance=True),
        confirmation=dict(nll=2.91, tokens=MI // 8, split="confirmation", status="completed"),
        execution_profile=ep["execution_profiles"][0],
    )
    if legacy_exit:
        assert ctl.ledger.decide(claim, "retry", failures=1, reason="runq rank state ['failed']")
        claim, _ = ctl.exchange.acquire(dict(kind="held", world=1, name=name, model=mid, policy_revision=revision),
                                        lambda _: None)
        p.update(job="fixture-" + claim.owner, runq="17", queue_key=claim.token, formal=row["old_formal_sha256"])
        p["confirmation"]["requested_tokens"] = MI // 8
        folder = ctl.directory.parent / "checkpoints/attempts" / claim.token
        bind(folder / "task.json", dict(kind="held", name=name, model=mid, binding=row["binding"], case=row["case"],
             world=1, limit=FORMAL, site=ctl.exchange.site, ownership_epoch=ctl.exchange.assignments[mid][1],
             backend="npu", threads=3, policy_revision=revision))
        bind(folder / "runq-receipt.json", dict(state="failed", reason="rank 0 exited 1", rc=1, key=claim.token, id=17))
        bind(folder / "confirmation" / p["seal"] / "results" / (mid + ".json"), p)
        bind(ctl.results / "sessions" / claim.owner / "allocation.json", dict(name=p["job"], backend=ctl.exchange.site,
             release=ctl.exchange.scope["release"], device_runtime=dict(protocol=sites.INDEPENDENT, program_revision="005")))
        (folder / "rank-0.log").write_text(repr(p) + "\n")
        assert ctl.ledger.decide(claim, "blocked", failures=2, reason="runq rank state ['failed']")
        return folder
    p["execution"] = dict(
        site=ctl.exchange.site,
        ownership_epoch=ctl.exchange.assignments[mid][1],
        threads=3,
        policy_revision=revision,
    )
    assert ctl.ledger.decide(claim, "completed", product=p)


def test_disconnected_sites_conflicting_claim_transfer_and_ordered_epochs(tmp_path):
    src, owners, manifest = fixture_release(tmp_path)
    cpu = setup_site(tmp_path / "cpu", src, owners, manifest, CPU_SITE)
    npu = setup_site(tmp_path / "npu", src, owners, manifest, NPU_SITE)
    with pytest.raises(ValueError, match="另一|其他"):
        cpu.attach_sites(NPU_SITE, owners)
    assert all(w["backend"] == "cpu" and w.get("case") == "s2-prefix" for w in cpu.ready())
    assert all(w["site_role"] == NPU_SITE for w in npu.ready())
    assert any(w["site_role"] == CPU_SITE for w in npu.ready(readonly=True, all_sites=True))
    # A cached formal work item must respect a release issued before its live acquisition.
    ready = next(w for w in npu.ready() if w.get("case") == "s2-prefix" and w["model"] == "tide-1")
    fresh = Study(src, npu.directory, npu.results, Ledger(npu.directory, "other"))
    fresh.attach_sites(NPU_SITE, owners)
    epoch1 = npu.exchange.transfer("tide-1", CPU_SITE, 0)
    assert not fresh.exchange.acquire(ready, lambda _: None)
    assert npu.exchange.transfer("tide-1", CPU_SITE, 0) == epoch1
    packet1 = tmp_path / "1.json.gz"
    npu.exchange.export(packet1)
    assert cpu.exchange.current_owners()["tide-1"] == NPU_SITE
    assert cpu.exchange.ingest(packet1)["new"] > 0
    assert cpu.exchange.ingest(packet1)["new"] == 0 and cpu.exchange.current_owners()["tide-1"] == CPU_SITE
    batch = cpu.exchange.transfer_list(["tide-1", "tide-0"], NPU_SITE, 1)
    assert [r["status"] for r in batch["models"]] == ["moved", "conflict"]
    assert cpu.exchange.transfer_list(["tide-1"], NPU_SITE, 1)["models"][0]["status"] == "already_moved"
    packet2 = tmp_path / "2.json"
    cpu.exchange.export(packet2)
    npu.exchange.ingest(packet2)
    assert npu.exchange.ownership("tide-1")["epoch"] == 2
    assert not npu.exchange.acquire(ready, lambda _: None)
    work = next(w for w in npu.ready() if w.get("case") == "s2-prefix" and w["model"] == "tide-1")
    barrier = threading.Barrier(2)

    def take():
        barrier.wait()
        return bool(npu.exchange.acquire(work, lambda _: None))

    def move():
        barrier.wait()
        try:
            fresh.exchange.transfer("tide-1", CPU_SITE, 2)
            return True
        except ValueError:
            return False

    with ThreadPoolExecutor(2) as pool:
        a, b = pool.submit(take), pool.submit(move)
        assert sorted((a.result(), b.result())) == [False, True]
    broken = packet(packet1)
    broken["release"] = "a" * 64
    write_packet(tmp_path / "foreign.json", broken)
    with pytest.raises(ValueError, match="发布"):
        cpu.exchange.ingest(tmp_path / "foreign.json")


def test_paired_recipe_requires_one_timing_population(tmp_path):
    src, owners, manifest = fixture_release(tmp_path)
    target = setup_site(tmp_path / "target", src, owners, manifest, NPU_SITE)
    model = "tide-0"
    binding = target.models[model]["binding"]
    for seed in (0, 1):
        for batch in (2, 4):
            accept(target, model, f"s{seed}-g{batch}r1", SCREEN)
    target.refresh()
    endpoints = target.endpoints[binding]
    decision = {**freeze_rule(target.spec(binding), endpoints, SCREEN), "development_binding": binding}
    assert target.exchange.proof.recipe_ready(decision, endpoints)
    endpoints[f"s1-g4r1@{SCREEN}"]["efs_timing"][0]["site"] = "other-chip-pool"
    with pytest.raises(ValueError, match="同一个计时站点"):
        target.exchange.proof.recipe_ready(decision, endpoints)


def test_incremental_reordered_exchange_seal_and_detached_1032_matches(tmp_path):
    src, owners, manifest = fixture_release(tmp_path, full=True)
    cr = tmp_path / "cpu"
    nr = tmp_path / "npu"
    cpu = setup_site(cr, src, owners, manifest, CPU_SITE)
    npu = setup_site(nr, src, owners, manifest, NPU_SITE)
    model = "tide-0"
    for j in (0, 1):
        for batch in (2, 4):
            accept(npu, model, f"s{j}-g{batch}r1", SCREEN)
    before = tmp_path / "before.gz"
    npu.exchange.export(before)
    assert npu.models[model]["binding"] not in npu.decisions
    for j in (0, 1):
        for batch in (2, 4):
            accept(npu, model, f"s{j}-g{batch}r1", FOLLOW)
    later = tmp_path / "later.gz"
    npu.exchange.export(later, since=before)
    assert npu.decisions[npu.models[model]["binding"]]["batch"] == 4
    # Deliver the evidence after its dependent recipe.
    data = packet(later)
    only_recipe = {**data, "events": [r for r in data["events"] if r["kind"] == "recipe"]}
    write_packet(tmp_path / "recipe-first.gz", only_recipe)
    assert cpu.exchange.ingest(tmp_path / "recipe-first.gz")["pending"]["recipes"] == 1
    assert cpu.models[model]["binding"] not in cpu.decisions
    cpu.exchange.ingest(later)
    assert cpu.decisions[cpu.models[model]["binding"]]["batch"] == 4
    cpu.exchange.ingest(before)
    assert cpu.exchange.ingest(before)["new"] == 0
    settings = Policy.__new__(Policy)
    settings.state, settings.models, settings.rows = cpu.directory, set(cpu.models), {}

    def new_policy(limit):
        body = read(src / "execution-policy.json")
        body["sites"][CPU_SITE]["worker_limit"] = limit
        path = tmp_path / f"cpu-limit-{limit}.json"
        path.write_bytes(wire(body))
        assert settings.replace(path) == body and settings.revision == current_revision(cpu)
        return settings.revision

    prefix_policy = new_policy(3)
    accept(cpu, model, "s2-prefix", MI)
    formal_policy = new_policy(7)
    accept(cpu, model, "s2-g4r1", FORMAL)
    cpu_pack = tmp_path / "formal-cpu.gz"
    cpu.exchange.export(cpu_pack)
    values = packet(cpu_pack)
    assert values["policies"].keys() == {prefix_policy, formal_policy}
    write_packet(tmp_path / "no-policy.gz", {**values, "policies": {}})
    with pytest.raises(ValueError, match="策略快照"):
        npu.exchange.ingest(tmp_path / "no-policy.gz")
    for mid in sorted(npu.models.keys() - {model}):
        if mid == "tide-1":
            accept(npu, mid, "s2-prefix", MI)
        accept(npu, mid, "s2-g2r1", FORMAL)
    assert not npu.seal
    npu.exchange.ingest(cpu_pack)
    assert current_revision(npu) == policy_revision(DEFAULT)
    assert (
        read(npu.directory / "execution-policies" / (prefix_policy + ".json"))["sites"][CPU_SITE][
            "worker_limit"
        ]
        == 3
    )
    assert npu.seal and len(npu.seal["models"]) == 466 and not cpu.seal
    seal_pack = tmp_path / "seal.gz"
    npu.exchange.export(seal_pack, since=later)
    only_seal = packet(seal_pack)
    only_seal["events"] = [r for r in only_seal["events"] if r["kind"] == "seal"]
    write_packet(tmp_path / "seal-first.gz", only_seal)
    assert cpu.exchange.ingest(tmp_path / "seal-first.gz")["pending"]["seal"] and not cpu.seal
    cpu.exchange.ingest(seal_pack)
    assert cpu.seal == npu.seal
    assert [w["model"] for w in cpu.ready() if w["kind"] == "held"] == [model]
    confirm(cpu, model)
    for mid in sorted(npu.models.keys() - {model}):
        confirm(npu, mid)
    final_cpu, final_npu = tmp_path / "held-cpu.gz", tmp_path / "held-npu.gz"
    cpu.exchange.export(final_cpu, since=cpu_pack)
    npu.exchange.ingest(final_cpu)
    assert npu.finish()
    npu.exchange.export(final_npu, since=seal_pack)
    cpu.exchange.ingest(final_npu)
    assert cpu.finish() and read(cpu.results / "final.json") == read(npu.results / "final.json")
    # Optional native results can arrive after the formal gate and carry only their two JSON evidence documents.
    mid = "tide-1"
    old = npu.data["native"][mid]
    name, fp = old["task"], old["fingerprint"]
    claim, _ = npu.exchange.acquire(dict(kind="native", world=1, name=name, model=mid), lambda _: None)
    dest = nr / "checkpoints" / "attempts" / claim.token / "output"
    body = dict(
        task_sha256=fp,
        model_id=mid,
        id=name,
        status="completed",
        checkpoint={"sha256": key("old-weight")},
        training={"tokens": FORMAL},
        validation_final={"nll": 3.2, "tokens": 16384},
    )
    bind(dest / "result.json", body)
    bind(dest / "project-verdict.json", dict(task=name, fingerprint=fp, status="completed"))
    assert npu.ledger.decide(
        claim,
        "completed",
        product=dict(
            checkpoint=body["checkpoint"]["sha256"],
            attempt=claim.token,
            fingerprint=fp,
            result=sha(dest / "result.json"),
            nll=3.2,
            execution=dict(
                site=NPU_SITE, ownership_epoch=0, threads=4, policy_revision=current_revision(npu)
            ),
        ),
    )
    old_packet = tmp_path / "old.gz"
    npu.exchange.export(old_packet, since=final_npu, checkpoints=nr / "checkpoints")
    assert cpu.exchange.ingest(old_packet)["new"] == 1
    out = tmp_path / "final.tar.gz"
    report = export(cr, src, cpu.directory, cr / "checkpoints", cpu.results, out)
    assert (report["status"], report["new_b"], report["confirmations"], report["confirmed_relations"]) == (
        "final",
        466,
        466,
        1032,
    )
    assert report["paired"] == 1
    unpack = tmp_path / "detached"
    with tarfile.open(out) as archive:
        assert all(not n.endswith(".pt") for n in archive.getnames())
        archive.extractall(unpack, filter="data")

    def recheck():
        return collect(
            None,
            unpack / "run",
            unpack / "release",
            unpack / "state",
            None,
            unpack / "results",
            detached=unpack,
        )

    assert recheck()["matching_relations"] == 1032
    assert set(report["execution_policy_revisions"]) == {
        prefix_policy,
        formal_policy,
        policy_revision(DEFAULT),
    }
    assert report["active_execution_policy"] == formal_policy
    old_config = unpack / "state" / "execution-policies" / (prefix_policy + ".json")
    saved_config = old_config.read_bytes()
    old_config.write_bytes(wire(DEFAULT))
    with pytest.raises(ValueError, match="策略快照摘要"):
        recheck()
    old_config.write_bytes(saved_config)
    own_task = "held/" + model
    decision_file = unpack / "state" / "tasks" / key(own_task) / "1" / "decision.json"
    accepted_file = unpack / "results" / "accepted" / (key(own_task) + ".json")
    originals = [p.read_bytes() for p in (decision_file, accepted_file)]
    for path in (decision_file, accepted_file):
        edited = read(path)
        edited["product"]["coverage"] = key("other training exposure")
        path.write_bytes(wire(edited))
    with pytest.raises(ValueError, match="训练覆盖摘要"):
        recheck()
    for path, body in zip((decision_file, accepted_file), originals):
        path.write_bytes(body)
    matches = read(unpack / "matches.json")
    matches[0]["confirmation_delta"] = 100
    (unpack / "matches.json").write_bytes(wire(matches))
    with pytest.raises(ValueError, match="匹配关系"):
        recheck()
    # Corrupted content rejected even if a transport tool recomputed the packet envelope checksum.
    changed = packet(cpu_pack)
    evt = next(r for r in changed["events"] if r["id"].endswith("@" + str(FORMAL)))
    ep = evt["value"]["decision"]["product"]["endpoint"]
    ep["checkpoints"][0]["sha256"] = "d" * 64
    changed["index"][evt["id"]] = hashed(evt)
    write_packet(tmp_path / "mutated.gz", changed)
    with pytest.raises(ValueError, match="不可变回执不一致"):
        npu.exchange.ingest(tmp_path / "mutated.gz")


def test_single_target_v6_seals_and_detached_client_confirms_full_cohort(tmp_path):
    src, owners, manifest = fixture_release(tmp_path, full=True, version="v6")
    assert set(owners.values()) == {NPU_SITE}
    run = tmp_path / "target-run"
    target = setup_site(run, src, owners, manifest, NPU_SITE)
    first = "tide-0"
    for limit in (SCREEN, FOLLOW):
        for seed in range(2):
            for batch in (2, 4):
                accept(target, first, f"s{seed}-g{batch}r1", limit)
        target.ready()
    for model in owners:
        if model in (first, "tide-1"):
            accept(target, model, "s2-prefix", MI)
        batch = 4 if model == first else 2
        accept(target, model, f"s2-g{batch}r1", FORMAL)
    ready = target.ready()
    assert len(ready) == 466 and all(r["kind"] == "held" for r in ready)
    for model in owners:
        confirm(target, model)
    target.ready()
    assert target.finish()
    assert read(target.results / "final.json")["schema"] == "tide-r3-efs-final/v6"
    tar = tmp_path / "single-target.tar.gz"
    report = export(run, src, target.directory, run / "checkpoints", target.results, tar)
    detached = tmp_path / "detached"
    with tarfile.open(tar) as bundle:
        assert not any(name.endswith(".pt") for name in bundle.getnames())
        bundle.extractall(detached, filter="data")
    readback = collect(None, detached/"run", detached/"release", detached/"state", None,
                       detached/"results", detached=detached)
    for value in (report, readback):
        assert (value["status"], value["new_b"], value["confirmations"], value["confirmed_relations"]) == (
            "final", 466, 466, 1032)


def bind_fixture_split(monkeypatch, manifest, binding):
    monkeypatch.setattr(sites, "BASE", manifest["release"])
    monkeypatch.setattr(sites, "MODEL", "tide-0")
    monkeypatch.setattr(exchange, "MODEL", "tide-0")
    monkeypatch.setattr(exchange, "BINDING", binding)


def test_field_split_preserves_started_target_and_fences_old_claim(tmp_path, monkeypatch):
    src, owners, manifest = fixture_release(tmp_path, version="v6")
    target = setup_site(tmp_path/"target", src, owners, manifest, NPU_SITE)
    first = "tide-0"
    bind_fixture_split(monkeypatch, manifest, target.models[first]["binding"])
    old = next(w for w in target.ready() if w["model"] == first and w["case"].startswith("s0-"))
    claim, _ = target.exchange.acquire(old, lambda _: None)
    with pytest.raises(ValueError, match="已有该模型的认领"):
        target.exchange.activate_field_split(write=True)
    assert target.ledger.inspect(claim.task)[2]["owner"] == claim.owner
    assert target.exchange.current_owners()[first] == NPU_SITE


def test_two_first_jobs_read_the_same_independent_partition(tmp_path, monkeypatch):
    src, owners, manifest = fixture_release(tmp_path, version="v6")
    first, second = [setup_site(tmp_path/"target", src, owners, manifest, NPU_SITE) for _ in range(2)]
    bind_fixture_split(monkeypatch, manifest, first.models["tide-0"]["binding"])
    for ctl in (first, second):
        ctl.exchange.activate_field_split(write=True)
        ctl.exchange.activate_independent(write=True)
    assert first.exchange.scope == second.exchange.scope
    assert set(second.exchange.scope["models"]) == owners.keys() - {"tide-0"}


def test_field_split_local_development_through_global_seal_and_detached_results(tmp_path, monkeypatch):
    src, owners, manifest = fixture_release(tmp_path, full=True, version="v6")
    nr, lr = tmp_path / "target", tmp_path / "local"
    target = setup_site(nr, src, owners, manifest, NPU_SITE)
    local = setup_site(lr, src, owners, manifest, sites.LOCAL)
    model = "tide-0"
    binding = target.models[model]["binding"]
    bind_fixture_split(monkeypatch, manifest, binding)
    old = next(w for w in target.ready() if w["model"] == model and w["case"].startswith("s0-"))
    for site in (target, local):
        site.exchange.activate_field_split(write=True)
        site.exchange.activate_field_split(write=True)
    assert target.exchange.acquire(old, lambda _: None) is None
    assert {w["model"] for w in local.ready()} == {model}
    assert model not in {w["model"] for w in target.ready()}
    for site in (target, local):
        assert site.capacity_exclusions(model, {"max_candidate_ranks": 1}) == []
    for limit in (SCREEN, FOLLOW):
        for seed in range(2):
            for batch in (2, 4):
                accept(local, model, f"s{seed}-g{batch}r1", limit)
        local.ready()
    accept(local, model, "s2-prefix", MI)
    readings = tmp_path / "development.gz"
    local.exchange.export(readings)
    assert binding not in local.decisions
    target.exchange.ingest(readings)
    assert target.exchange.ingest(readings)["new"] == 0
    assert target.decisions[binding]["batch"] == 4
    for mid in sorted(set(owners) - {model}):
        if mid == "tide-1":
            accept(target, mid, "s2-prefix", MI)
        accept(target, mid, "s2-g2r1", FORMAL)
    recipe = tmp_path / "recipes.gz"
    target.exchange.export(recipe)
    local.exchange.ingest(recipe)
    assert [(w["case"], w["ownership_epoch"]) for w in local.ready()] == [("s2-g4r1", 1)]
    accept(local, model, "s2-g4r1", FORMAL)
    formal = tmp_path / "formal.gz"
    local.exchange.export(formal, since=readings)
    target.exchange.ingest(formal)
    seal = tmp_path / "seal.gz"
    target.exchange.export(seal, since=recipe)
    local.exchange.ingest(seal)
    assert [w["model"] for w in local.ready() if w["kind"] == "held"] == [model]
    confirm(local, model)
    for mid in sorted(set(owners) - {model}):
        confirm(target, mid)
    held = tmp_path / "held.gz"
    local.exchange.export(held, since=formal)
    target.exchange.ingest(held)
    assert target.finish()
    archive = tmp_path / "field-results.tar.gz"
    report = export(nr, src, target.directory, nr/"checkpoints", target.results, archive)
    assert (report["status"], report["new_b"], report["confirmed_relations"]) == ("final", 466, 1032)
    root = tmp_path / "detached"
    with tarfile.open(archive) as tar:
        tar.extractall(root, filter="data")
    verify = collect(None, root/"run", root/"release", root/"state", None, root/"results", detached=root)
    assert verify["confirmations"] == 466
    assert read(root/"comparisons.json")[model]["formal_site"] == sites.LOCAL


def test_independent_sites_finish_without_exchange_and_merge_only_final_returns(tmp_path, monkeypatch):
    from r3_efs.offline import merge_results
    src, owners, manifest = fixture_release(tmp_path, full=True, version="v6")
    local = setup_site(tmp_path/"local", src, owners, manifest, sites.LOCAL)
    target = setup_site(tmp_path/"target", src, owners, manifest, NPU_SITE)
    model = "tide-0"
    binding = local.models[model]["binding"]
    bind_fixture_split(monkeypatch, manifest, binding)
    for ctl in (local, target):
        ctl.exchange.activate_field_split(write=True)
    # An update-01 screen is a retained historical record on the target.
    accept(local, model, "s0-g2r1", SCREEN)
    early = tmp_path/"early.gz"
    local.exchange.export(early)
    target.exchange.ingest(early)
    # Migrate with a fresh process, as the deployment does.
    target = setup_site(tmp_path/"target", src, owners, manifest, NPU_SITE)
    for ctl in (local, target):
        ctl.exchange.activate_independent(write=True)
        ctl.exchange.activate_independent(write=True)
    assert all(w["model"] != model for w in target.ready(all_sites=True))
    assert (binding, "s0-g2r1@" + str(SCREEN)) not in target.products
    for limit in (SCREEN, FOLLOW):
        for seed in range(2):
            for batch in (2, 4):
                if limit != SCREEN or seed or batch != 2:
                    accept(local, model, f"s{seed}-g{batch}r1", limit)
        local.ready()
    accept(local, model, "s2-prefix", MI)
    assert local.decisions[binding]["batch"] == 4
    assert not local.seal
    accept(local, model, "s2-g4r1", FORMAL)
    assert [w["model"] for w in local.ready()] == [model]
    assert set(local.seal["models"]) == {model}
    # Exercise the actual _held entry point with a stand-in for the expensive tensor evaluation.
    from types import SimpleNamespace
    import tide_efs
    attempt = tmp_path / "held-attempt"
    area = attempt / "models" / binding
    area.mkdir(parents=True)
    (area / "spec.json").write_bytes((src / "specs" / (binding + ".json")).read_bytes())
    seal_hash = hashed(local.seal)
    bind(attempt / "confirmation" / seal_hash / "list.json", local.seal)
    bind(attempt / "task.json", dict(kind="held", name="held/" + model, binding=binding,
                                     case="s2-g4r1", site=sites.LOCAL))
    with monkeypatch.context() as patch:
        from unittest.mock import Mock
        evaluate = Mock(return_value={"confirmation": {"status": "completed"}})
        evaluator = SimpleNamespace(__file__=src / "worker/tide_calibration_products.py", confirm_endpoint=evaluate)
        patch.setitem(sys.modules, "tide_calibration_products", evaluator)
        patch.setattr(sys, "argv", ["job.py", "_held", str(area), seal_hash, model, attempt.name])
        receipt = {"protocol": sites.INDEPENDENT}
        patch.setenv("TIDE_R3_SITE", NPU_SITE)
        with pytest.raises(ValueError, match="本站确认"):
            tide_efs.main(release=src, runtime_receipt=receipt)
        patch.setenv("TIDE_R3_SITE", sites.LOCAL)
        assert tide_efs.main(release=src, runtime_receipt=receipt) == 0
        args, kwargs = evaluate.call_args
        assert args[:5] == (area, local.seal["models"][model], model, seal_hash, attempt.name)
        assert kwargs["evaluation_tokens"] == 131072 and kwargs["formal_tokens"] == FORMAL
    confirm(local, model)
    local.ready()
    assert local.finish() and not target.seal

    def returned(ctl, name):
        run = ctl.directory.parent
        out = tmp_path/(name + ".tar.gz")
        export(run, src, ctl.directory, run/"checkpoints", ctl.results, out, require_site_final=True)
        return out

    local_file = returned(local, "local-results")
    with pytest.raises(ValueError, match="本站仍有"):
        returned(target, "premature")
    assert not (tmp_path/"premature.tar.gz").exists()
    for mid in sorted(set(owners) - {model}):
        if mid == "tide-1":
            accept(target, mid, "s2-prefix", MI)
        accept(target, mid, "s2-g2r1", FORMAL)
    assert len(target.ready()) == 465
    from r3_efs.confirmations import recover_confirmations
    for mid in sorted(set(owners) - {model, "tide-1"}):
        confirm(target, mid)
    held = confirm(target, "tide-1", legacy_exit=True)
    target.ready()
    assert not target.finish()
    genuine = (held / "rank-0.log").read_bytes()
    (held / "rank-0.log").write_text("RuntimeError: unexpected failure\n")
    rejected = recover_confirmations(target, held.parents[1])
    assert rejected["recovered"] == [] and list(rejected["skipped"]) == ["held/tide-1"] and not rejected["site_final"]
    (held / "rank-0.log").write_bytes(genuine)
    restored = recover_confirmations(target, held.parents[1])
    assert restored == dict(recovered=["held/tide-1"], skipped={}, confirmations=465, site_final=True)
    assert recover_confirmations(target, held.parents[1])["recovered"] == []
    target_file = returned(target, "target-results")
    result = tmp_path/"merged.json"
    with pytest.raises(ValueError, match="重复"):
        merge_results([local_file, local_file], result, collect)
    joined = merge_results([target_file, local_file], result, collect)
    assert [joined[k] for k in ("new_b","confirmations","confirmed_relations","cross_site_relations")] == [466,466,1032,3]
    assert merge_results([local_file, target_file], result, collect) == joined
    assert read(result)["models"][model]["formal_site"] == sites.LOCAL
    coverage = read(result)["cross_site_development"]["coverage"]
    assert len(coverage) == 6 and all(item["status"] == "unavailable" for item in coverage)
