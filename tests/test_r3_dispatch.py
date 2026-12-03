"""Exercise R3 admission against the public runq 1.4 JSON shapes, without devices."""

from pathlib import Path
from types import SimpleNamespace
import json
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from r3_efs.dispatch import AccountQueue, MIB, cpu_backfill, cpu_opening, missing_inputs, offer, submission
from r3_efs.ledger import Claim, key


def cpu(threads, seconds=100):
    return dict(backend="cpu", world=1, threads=threads, ram_mib=1, estimated_seconds=seconds)


def npu(n, mode="exclusive", seconds=100, hbm=4, share=1):
    return dict(
        backend="npu",
        world=n,
        threads=1,
        ram_mib=1,
        hbm_mib=hbm,
        chip_mode=mode,
        share_width=share,
        estimated_seconds=seconds,
    )


def inventory():
    chips = {str(i): dict(health="OK", used=0, total=16 * MIB, processes=[]) for i in [3, 7, 8, 12]}
    return dict(
        capacity=dict(
            threads=160,
            thread_budget=32,
            ram_budget=2048 * MIB,
            available_threads=32,
            available_ram_bytes=2048 * MIB,
        ),
        cards={"20": dict(health="OK", chips=chips)},
        runq_status={"jobs": []},
    )


def test_fragmented_jobs_never_protect_or_claim_a_group_they_cannot_host(tmp_path):
    from r3_efs.ledger import Ledger

    small = inventory()
    chip = small["cards"]["20"]["chips"]["3"]
    small["cards"]["20"]["chips"] = {"3": chip}
    small["capacity"]["prior_jobs"] = [queue_job("using-host", cpu(30))]
    wide, single = npu(4), npu(1)
    assert offer(wide, small, {}, {}) == (None, "instance_chip_count")
    assert offer(single, small, {}, {})[1] == "ready"
    a, b = Ledger(tmp_path, "one"), Ledger(tmp_path, "four")
    assert a.acquire("one-rank", lambda _: None)
    assert not a.inspect("four-rank")[2]
    bigger = inventory()
    bigger["capacity"]["prior_jobs"] = small["capacity"]["prior_jobs"]
    assert offer(wide, bigger, {}, {}) == (None, "waiting_for_site_host_budget")
    bigger["capacity"]["prior_jobs"] = []
    places, reason = offer(wide, bigger, {}, {})
    assert reason == "ready" and len({p["physical"] for p in places}) == 4
    first, _ = b.acquire("four-rank", lambda _: None)
    assert not a.acquire("four-rank", lambda _: None)
    b.decide(first, "released", recovery={"tokens": 1024})
    assert offer(wide, small, {}, {})[0] is None
    second, previous = b.acquire("four-rank", lambda _: None)
    assert second.generation == 2 and previous["recovery"] == {"tokens": 1024}
    bigger["cards"]["20"]["chips"]["12"]["total"] = MIB
    assert offer(wide, bigger, {}, {}) == (None, "instance_chip_health_or_hbm")


def queue_job(name, work, remaining=100, physical=()):
    now = time.time()
    b = work["backend"]
    req = dict(threads={b: work["threads"]}, ram={b: work["ram_mib"] * MIB}, estimated_seconds=remaining + 1)
    if b == "npu":
        req.update(
            chips=work["world"],
            chip_mode=work["chip_mode"],
            max_chip_workers=work["share_width"],
            hbm=work["hbm_mib"] * MIB,
        )
    return dict(
        job_key=name,
        unit="queue-" + name,
        state="running",
        backend=b,
        assigned=now - 1,
        request=req,
        target="auto",
        placements=[dict(card=20, physical=p) for p in physical],
    )


def local(row, w):
    # The receipt is authoritative even when the offer guessed different chip identities.
    return dict(
        work=w,
        keys=[row["job_key"]],
        queue_state=row["state"],
        receipt=row,
        boards=[dict(card=20, physical=3)] * w["world"],
    )


def test_exact_chip_receipts_and_hbm_reservations():
    rep = inventory()
    work = npu(1, "shared", hbm=11, share=2)
    row = queue_job("busy", work, physical=[12])
    rep["runq_status"]["jobs"] = [row]
    actual = rep["cards"]["20"]["chips"]["12"]
    actual.update(used=3 * MIB, processes=[dict(pid=10, unit=row["unit"], bytes=3 * MIB)])
    rep["cards"]["20"]["chips"]["3"].update(used=1 * MIB, processes=[dict(pid=20, unit=None, bytes=MIB)])
    active = {"R3": local(row, work)}
    wide = npu(2)
    accepted, why = offer(wide, rep, active, {})
    assert why == "ready" and [r["physical"] for r in accepted] == [7, 8]
    # The physical 12 chip has 13 MiB raw free, 8 MiB outstanding, 5 MiB actually bookable.
    rep["cards"]["20"]["chips"] = {"12": actual}
    assert offer(npu(1, "shared", hbm=6, share=2), rep, active, {})[0] is None
    assert offer(npu(1, "shared", hbm=5, share=2), rep, active, {})[1] == "ready"
    row["request"]["max_chip_workers"] = 1
    assert offer(npu(1, "shared", hbm=5, share=2), rep, active, {})[0] is None


def test_group_opening_allows_only_timely_fill_on_reserved_chips():
    rep = inventory()
    busy = npu(1)
    row = queue_job("busy", busy, remaining=90, physical=[12])
    active = {"busy": local(row, busy)}
    rep["runq_status"]["jobs"] = [row]
    gang = npu(4)
    offered, why = offer(gang, rep, active, {})
    assert why == "waiting_group" and len({s["physical"] for s in offered}) == 4
    active["protected"] = dict(
        work={**gang, "pending_start_window": True}, keys=["wide"], queue_state="queued"
    )
    assert offer(npu(1, "shared", seconds=10, share=2), rep, active, {})[0] is None
    rep["runq_status"]["chip_reservations"] = [
        dict(
            job=99, card=20, chip=p, hbm_bytes=4 * MIB, exclusive=True, estimated_start_unix=time.time() + 85
        )
        for p in [3, 7, 8, 12]
    ]
    assert offer(npu(1, "shared", seconds=10, share=2), rep, active, {})[1] == "ready"
    assert (
        offer({**npu(1, "shared", seconds=10, share=2), "reservation_seconds": 95}, rep, active, {})[0]
        is None
    )
    assert offer(npu(1, "shared", seconds=95, share=2), rep, active, {})[0] is None
    rep["runq_status"]["chip_reservations"][0]["estimated_start_unix"] = None
    assert offer(npu(1, "shared", seconds=10, share=2), rep, active, {})[0][0]["physical"] != 3
    rep["capacity"]["available_threads"] = 0
    assert offer(npu(1, "shared", seconds=10, share=2), rep, active, {})[0] is None


def test_busy_host_can_start_single_while_peer_owns_the_group(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "pilotlab"))
    from r3_efs import node
    from r3_efs.ledger import Ledger

    ledger = Ledger(tmp_path / "state", "this-instance")
    peer = Ledger(ledger.state, "other-instance")
    peer.heartbeat()
    peer.acquire("wide", lambda _: None)
    tasks = [dict(npu(n), name=name, order=i) for i, (name, n) in enumerate((("wide", 4), ("single", 1)))]
    report = inventory()
    report["capacity"]["prior_jobs"] = [queue_job("host-busy", cpu(30))]
    assert offer(tasks[0], report, {}, {}) == (None, "waiting_for_site_host_budget")
    assert offer(tasks[1], report, {}, {})[1] == "ready"
    policy = SimpleNamespace(config={"sites": {node.NPU: {}}}, refresh_evidence=lambda _: None,
                             work=lambda items, *_: items)
    study = SimpleNamespace(ledger=ledger, release=tmp_path, results=tmp_path / "results", ready=lambda _: tasks,
                            strategy=lambda: {}, execution_policy=policy, capacity_placement=lambda w, *a, **k: (w, None),
                            exchange=SimpleNamespace(acquire=lambda w, recover: ledger.acquire(w["name"], recover)),
                            finish=lambda: ledger.inspect("single")[1] is not None)
    (tmp_path / "objects.json").write_text("{}")
    engine = SimpleNamespace(recovery=lambda _: None, commands=lambda *_: [["true"]], product=lambda *_: {},
                             folder=lambda claim: tmp_path / claim.token)
    submissions = []

    def submit(w, c, cmds, boards, *_):
        submissions.append(w["name"])
        return dict(work=w, claim=c, keys=[w["name"]], boards=boards, port=4000)

    queue = SimpleNamespace(report=lambda: report, submit=submit, states=lambda _: ["completed"], close=lambda: None)
    monkeypatch.setattr(node, "observed_runtime", lambda: node.migration.TARGET)
    monkeypatch.setattr(node, "Execution", lambda *_, allocation: engine)
    monkeypatch.setattr(node, "Queue", lambda *_: queue)
    monkeypatch.setattr(node, "missing_inputs", lambda *_: [])
    args = SimpleNamespace(site="test", task=None, idle_exit=1, resume_from=None)
    node.serve(args, study, tmp_path, tmp_path, {"release": "e" * 64}, None)
    assert submissions == ["single"] and ledger.inspect("single")[1]["status"] == "completed"
    assert ledger.inspect("wide")[2]["owner"] == peer.owner


def test_submission_reserves_shared_elapsed_time_and_clean_card_mode(tmp_path):
    env = dict(MAFLOW_WORK=".", MAFLOW_RUN="test", TIDE_EFS_ALLOCATION="allocation", TIDE_EFS_STATIC="1")
    w = {**npu(1, "shared", seconds=10, share=2), "reservation_seconds": 19, "order": 0}
    args, _ = submission(tmp_path, w, Claim("probe", 1, "local"), [["/bin/true"]], [], tmp_path, env)
    assert args[args.index("--estimated-seconds") + 1] == "19" and "--reserve-chip" not in args
    clean, _ = submission(
        tmp_path,
        {**w, "chip_mode": "exclusive"},
        Claim("probe", 1, "local"),
        [["/bin/true"]],
        [],
        tmp_path,
        env,
    )
    assert "--reserve-chip" in clean


def test_inherited_cpu_jobs_and_site_window(tmp_path, monkeypatch):
    owner = "a" * 32
    current = "b" * 32
    (tmp_path / owner).mkdir()
    (tmp_path / current).mkdir()
    a, b, c = cpu(8), cpu(4), cpu(4)
    akey = Claim("former", 1, owner).token
    previous = queue_job(akey, a, remaining=30)
    active_row = queue_job("current", b, remaining=90)
    foreign = queue_job("unrelated-" + owner, c, remaining=300)
    queue = AccountQueue(None, tmp_path / current, {}, None)
    status = dict(
        jobs=[previous, active_row, foreign],
        limits=dict(threads=20, ram=None, cpu=40),
        available_ram_bytes=512 * MIB,
        available_threads=4,
        committed_ram_bytes=3 * MIB,
    )
    monkeypatch.setattr(queue, "call", lambda *a, **kw: status)
    report = queue.report()
    active = {"cur": local(active_row, b)}
    cap = {"thread_budget": 16}
    assert report["capacity"]["prior_threads"] == 8 and report["capacity"]["prior_workers"] == 1
    assert offer(cpu(4), report, active, cap)[1] == "ready"
    assert offer(cpu(10), report, active, cap)[0] is None
    opening = cpu_opening(cpu(10), report, active, cap)
    assert time.time() + 25 < opening < time.time() + 35
    assert cpu_backfill(cpu(4, 5), cpu(10), opening, report, active, cap)
    assert not cpu_backfill(cpu(4, 130), cpu(10), opening, report, active, cap)
    assert cpu_backfill(cpu(2, 130), cpu(10), opening, report, active, cap)


def test_missing_native_descriptor_and_updated_recovery(tmp_path):
    obj = tmp_path / "objects"
    cp = tmp_path / "checkpoints"
    obj.mkdir()
    (cp / "objects").mkdir(parents=True)
    src = tmp_path / "release"
    (src / "native").mkdir(parents=True)
    base = src / "payload/bases/b"
    base.mkdir(parents=True)
    (base / "copied").write_bytes(b"x")
    desc = dict(
        source="b",
        base_manifest={"files": {"copied": {"sha256": "inline-base"}, "absent": {"sha256": "base-object"}}},
        references={"i": {"bytes": "", "sha256": "inline-evidence"}, "o": {"sha256": "ref-body"}},
    )
    descriptor = src / "native/fp.json"
    descriptor.write_text(json.dumps({"descriptor": desc}))
    study = SimpleNamespace(
        release=src,
        data={"native": {"m": {"fingerprint": "fp", "resume": {"sha256": "old-cp"}}}},
        seen={key("R3"): True},
        ledger=SimpleNamespace(
            inspect=lambda name: (2, {"recovery": {"resume": {"sha256": "new-cp"}}}, None)
        ),
    )
    w = dict(name="R3", model="m", kind="native")
    assert missing_inputs(study, w, obj, cp) == ["base-object", "new-cp", "ref-body"]
    descriptor.unlink()  # Frozen descriptor discovery is cached; import can still add object bodies.
    (obj / "base-object").touch()
    (cp / "objects/new-cp").touch()
    (obj / "ref-body").touch()
    assert missing_inputs(study, w, obj, cp) == []
