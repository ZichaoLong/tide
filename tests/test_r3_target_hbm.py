from pathlib import Path
import sys
from types import SimpleNamespace


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from r3_efs.hbm import MIB, TargetMemory, instance_memory, padded, sample, save_allocator_peak
from r3_efs.ledger import Ledger, bind
from r3_efs.probe_wait import ProbeIntervals, observed_idle


def test_idle_time_excludes_gaps_and_duplicate_cross_job_offers(tmp_path):
    row = dict(model="m", task="waiting", host="host", boards=[dict(card=0, physical=0)])
    for session_id in ("a", "b"):
        path = tmp_path / "sessions" / session_id
        path.mkdir(parents=True)
        meter = ProbeIntervals(path)
        for now in (1, 21, 41, 101, 111):
            meter.observe(row, now=now)
        meter.observe(None, now=115)
    report = observed_idle(tmp_path)
    assert report["observed_idle_chip_hours_lower_bound"] == round(50 / 3600, 5)
    assert report["by_model_chip_hours"] == {"m": round(50 / 3600, 5)}
    assert observed_idle(tmp_path, "other")["by_model_chip_hours"] == {}


def session(root, owner):
    ledger = Ledger(root, owner)
    ledger.target_memory = TargetMemory()
    ledger.heartbeat()
    return ledger


def work(task, world=1):
    return dict(name=task, kind="segment", binding="binding", model="model", hbm_batch=8, hbm_stage="prefix",
                world=world, hbm_mib=64000, chip_mode="shared" if world == 1 else "exclusive",
                share_width=2 if world == 1 else 1, estimated_seconds=600, reservation_seconds=900)


def inventory(world=1, **change):
    return {f"{i}/{i}": dict(dict(chip_model="910B1", driver={"version": "25.5.1"}, image_digest="r2",
                                 runtime={"torch": "2.10"}, total_mib=65536, available_mib=60 * 1024), **change)
            for i in range(world)}


def receipt(claim, world, mode="exclusive", mib=22000):
    return dict(key=claim.token, id=17, generation=2, state="completed", backend="npu", request=dict(chip_mode=mode),
                placements=[dict(card=i, physical=i) for i in range(world)],
                rank_observations=[dict(rank=i, physical_chip=i, job=17, generation=2, samples=3,
                                        missing_process_samples=0, external_seen=0, max_queue_peers=0,
                                        peak_hbm_bytes=(mib + i) * MIB) for i in range(world)])


def measured(tmp, ledger, item, chips):
    planned = ledger.target_memory.plan(item, instance_memory(chips))
    claim = ledger.claim(item["name"], 1)
    assert ledger.target_memory.probe(planned, ledger, claim)
    records = {}
    for i in range(item["world"]):
        bind(tmp / f"hbm-rank-{i}.json", dict(rank=i, physical=i, allocated_bytes=17000 * MIB,
                                              reserved_bytes=(21000 + 2000 * i) * MIB))
        records[f"done-{i}.json"] = dict(executed_train_tokens=128)
    rec = receipt(claim, item["world"])
    observation = sample(planned, claim, rec, chips, folder=tmp, product=dict(records=records))
    return claim, planned, rec, observation


def test_two_jobs_first_probe_and_reuse_after_controller_exit(tmp_path):
    a = session(tmp_path, "first")
    b = session(tmp_path, "second")
    chips = inventory()
    item = work("seed0")
    claim, plan, rec, obs = measured(tmp_path / "attempt", a, item, chips)
    assert (plan["chip_mode"], plan["hbm_mib"]) == ("exclusive", 60 * 1024)
    other = b.target_memory.plan(work("seed1"), instance_memory(chips))
    assert not b.target_memory.probe(other, b)
    assert b.target_memory.probe(other, b, independent=True)
    assert not b.target_memory.probe({**other, "capacity_watch": True}, b, independent=True)
    second = b.claim("seed1", 1)
    assert b.target_memory.probe(other, b, second, independent=True)
    assert not b.target_memory.probe({**other, "chip_mode": "shared"}, b, second, independent=True)
    assert b.target_memory.probe(b.target_memory.plan({**item, "hbm_batch": 16}, instance_memory(chips)), b)
    assert obs["qualified"] and obs["peak_mib"] == 22000
    a.decide(claim, "completed", product={"execution": {"target_hbm": obs}})
    new = session(tmp_path, "replacement")
    new.inspect("seed0")
    after = new.target_memory.plan(work("seed1"), instance_memory(chips))
    assert (after["chip_mode"], after["hbm_mib"]) == ("shared", padded(22000))
    assert after["hbm_mib"] * 2 < 60 * 1024
    for changed in (inventory(chip_model="different"), inventory(driver={"version": "new"}), inventory(image_digest="r3")):
        assert new.target_memory.plan(item, instance_memory(changed))["chip_mode"] == "exclusive"
    for altered in ({"binding": "other"}, {"hbm_batch": 16}, {"kind": "held"}):
        assert new.target_memory.plan({**item, **altered}, instance_memory(chips))["target_memory"]["source"] == "first_exclusive"
    assert new.target_memory.plan({**item, "manual_hbm_mib": 31500}, instance_memory(chips))["hbm_mib"] == 31500
    small = new.target_memory.plan(item, instance_memory(inventory(available_mib=22500)))
    assert small["chip_mode"] == "exclusive" and small["hbm_mib"] == 22500


def test_rank_max_missing_and_interference_and_live_overrun(tmp_path):
    a = session(tmp_path, "first")
    b = session(tmp_path, "other")
    chips = inventory(4)
    c, plan, rec, obs = measured(tmp_path / "attempt", a, work("four-rank", 4), chips)
    assert obs["qualified"] and obs["peak_mib"] == 27000 and len(obs["ranks"]) == 4
    assert a.target_memory.plan(work("one"), instance_memory(chips))["target_memory"]["key"] != obs["key"]
    product = {"records": {f"done-{i}.json": {"executed_train_tokens": 0} for i in range(4)}}
    assert not sample(plan, c, rec, chips, folder=tmp_path / "attempt", product=product)["qualified"]
    for row in product["records"].values():
        row["executed_train_tokens"] = 128
    rec["rank_observations"][3]["external_seen"] = 1
    assert not sample(plan, c, rec, chips, folder=tmp_path / "attempt", product=product)["qualified"]
    assert sample(plan, c, {**rec, "key": "other-attempt"}, chips) is None
    a.target_memory.publish_overrun(a, {**plan, "hbm_mib": 20000}, obs)
    b.target_memory.refresh_live(tmp_path)
    joined = b.target_memory.profiles[obs["key"]]
    assert joined["peak_mib"] == 27000 and not joined["qualified"]
    missing = {**chips, "0/0": {**chips["0/0"], "chip_model": None}}
    assert a.target_memory.plan(work("four-rank", 4), instance_memory(missing))["target_memory"]["key"] is None
    assert sample(plan, c, rec, missing) is None


def test_shared_oom_only_fences_the_matching_recipe(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "pilotlab"))
    from r3_efs import node
    a = session(tmp_path, "first")
    chips = inventory()
    c, plan, rec, obs = measured(tmp_path / "attempt", a, work("first"), chips)
    a.decide(c, "completed", product={"execution": {"target_hbm": obs}})
    a.inspect(c.task)
    shared = a.target_memory.plan(work("short"), instance_memory(chips))
    failed = a.claim("short", 1)
    engine = SimpleNamespace(folder=lambda _: tmp_path / "attempt", recovery=lambda _: None)
    (engine.folder(failed) / "rank-0.log").write_text("Traceback (most recent call last):\n"
        "RuntimeError: NPU out of memory. Tried to allocate 2.00 GiB "
        "(NPU 0; 64.00 GiB total capacity; 36.00 GiB already allocated; 0 bytes free; 36.00 GiB reserved)\n")
    rec = {**receipt(failed, 1, "shared", 39000), "state": "failed"}
    disposition, reason, _ = node.classify_failure(engine, {**shared, "backend": "npu"}, failed, rec, "release", "exit")
    assert disposition == "shared_oom"
    failure = sample(shared, failed, rec, chips, shared_oom=True)
    node.fail_attempt(engine, a, failed, None, 0, reason, disposition=disposition, target_hbm=failure)
    b = session(tmp_path, "replacement")
    b.inspect("first")
    assert b.inspect("short")[1]["status"] == "retry"
    planned = b.target_memory.plan(work("short"), instance_memory(chips))
    assert planned["chip_mode"] == "exclusive" and planned["hbm_mib"] == padded(39000)
    assert b.target_memory.status("model")["exclusive_after_shared_oom"] == 1


def test_lost_probe_is_reclaimable_and_allocator_peak_is_durable(tmp_path, monkeypatch):
    a = session(tmp_path, "gone")
    b = session(tmp_path, "peer")
    item = a.target_memory.plan(work("lost"), instance_memory(inventory()))
    c = a.claim("lost", 1)
    assert a.target_memory.probe(item, a, c)
    now = [0]
    b.clock = lambda: now[0]
    assert not b.target_memory.probe(item, b)
    now[0] += b.lease + 1
    new = b.claim("other-seed", 1)
    assert b.target_memory.probe(item, b, new)
    # The rank wrapper runs even on a training exception.
    area = tmp_path / "attempt/models/binding"
    area.mkdir(parents=True)
    monkeypatch.setenv("TIDE_R3_SITE", "target-npu")
    monkeypatch.setenv("RUNQ_DEVICE", "npu:0")
    monkeypatch.setenv("RUNQ_PHYSICAL_CHIP", "7")
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(npu=SimpleNamespace(is_initialized=lambda: True,
                        max_memory_reserved=lambda: 500, max_memory_allocated=lambda: 450)))
    save_allocator_peak(area, 0)
    from r3_efs.assets import read
    assert read(area.parents[1] / "hbm-rank-0.json") == dict(rank=0, physical=7, reserved_bytes=500, allocated_bytes=450)


def test_controller_reopens_shared_ledger_and_dispatches_with_measured_request(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "pilotlab"))
    from r3_efs import node
    from r3_efs.assets import put

    put(tmp_path / "objects.json", {})
    report = dict(capacity=dict(threads=32, thread_budget=32, ram_budget=32000*MIB,
                                available_threads=32, available_ram_bytes=32000*MIB),
                  cards={"0": dict(health="OK", chip_model="910B1", process_table_observed=True,
                                   chips={"0": dict(health="OK", total=65536*MIB, used=3418*MIB, processes=[])})},
                  runq_status={"jobs": []}, driver_version="25.5.1")
    folder = lambda c: tmp_path / "checkpoints/attempts" / c.token
    launched = []

    def commands(item, claim, *_):
        put(folder(claim) / "task.json", item)
        return [["true"]]

    def submit(item, claim, cmds, boards, *_):
        launched.append((item["chip_mode"], item["hbm_mib"]))
        bind(folder(claim) / "hbm-rank-0.json", dict(rank=0, physical=0, reserved_bytes=22500*MIB, allocated_bytes=19000*MIB))
        return dict(work=item, claim=claim, keys=[claim.token], boards=boards, port=4000)

    engine = SimpleNamespace(folder=folder, recovery=lambda _: None, commands=commands,
                             product=lambda *_: {"records": {"done-0.json": {"executed_train_tokens": 128}}})
    queue = SimpleNamespace(report=lambda: report, submit=submit, states=lambda _: ["completed"], close=lambda: None,
                            receipt=lambda x: receipt(x["claim"], 1, x["work"]["chip_mode"]))
    monkeypatch.setattr(node, "observed_runtime", lambda: node.migration.TARGET)
    monkeypatch.setattr(node, "Execution", lambda *_, **kw: engine)
    monkeypatch.setattr(node, "Queue", lambda *_: queue)
    monkeypatch.setattr(node, "missing_inputs", lambda *_: [])
    # A peer on a separate instance already owns this recipe's primary trial.
    # The first local seed still fills an immediately free chip, exclusively.
    chips = inventory()
    monkeypatch.setattr(node, "chip_profiles", lambda *a, **kw: chips)
    remote = session(tmp_path / "state", "remote")
    primary = remote.claim("remote-seed", 1)
    peer_work = remote.target_memory.plan(work("remote-seed"), instance_memory(chips))
    assert remote.target_memory.probe(peer_work, remote, primary)
    for name in ("seed0", "seed1"):
        ledger = session(tmp_path / "state", name)
        item = {**work(name), "backend": "npu", "site": "target-npu", "ram_mib": 1000, "threads": 4, "order": 0}
        # A newly started controller scans authoritative task generations before deriving ready work.
        def ready(_, *, include_capacity_waits):
            assert include_capacity_waits
            for prior in ("seed0", "seed1"):
                ledger.inspect(prior)
            return [item]
        study = SimpleNamespace(ledger=ledger, release=tmp_path, results=tmp_path / "results", ready=ready,
                    strategy=lambda: {}, execution_policy=SimpleNamespace(config={"sites": {node.NPU: {}}},
                    refresh_evidence=lambda _: None, work=lambda tasks, *_: tasks),
                    capacity_placement=lambda w, *a, **k: (w, None),
                    exchange=SimpleNamespace(acquire=lambda w, recover: ledger.acquire(w["name"], recover)),
                    finish=lambda: ledger.inspect(name)[1] is not None)
        node.serve(SimpleNamespace(site="target", task=None, idle_exit=1, resume_from=None),
                   study, tmp_path, tmp_path / "checkpoints", {"release": "e"*64}, None)
        assert ledger.inspect(name)[1]["status"] == "completed"
    assert launched == [("exclusive", 60*1024), ("shared", padded(22500))]
    assert remote.inspect("remote-seed")[1] is None


def test_unattributed_shared_oom_retries_just_that_task_exclusively(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "pilotlab"))
    from r3_efs.node import fail_attempt
    ledger = session(tmp_path, "first")
    chips = inventory()
    first, _, _, obs = measured(tmp_path / "attempt", ledger, work("first"), chips)
    ledger.decide(first, "completed", product={"execution": {"target_hbm": obs}})
    failed = ledger.claim("short", 1)
    fail_attempt(SimpleNamespace(recovery=lambda _: None), ledger, failed, None, 0,
                 "shared rank OOM, placement sample unavailable", disposition="shared_oom")
    fresh = session(tmp_path, "next")
    fresh.inspect("first")
    fresh.inspect("short")
    assert fresh.target_memory.plan(work("short"), instance_memory(chips))["chip_mode"] == "exclusive"
    assert fresh.target_memory.plan(work("another-short"), instance_memory(chips))["chip_mode"] == "shared"
