import json
import multiprocessing
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from r3_efs import target_placement
from r3_efs.assets import put
from r3_efs.dispatch import local_group_opening, offer, submission, target_offer
from r3_efs.ledger import Claim, Ledger
from r3_efs.sites import TARGET
from test_r3_dispatch import inventory, local, npu, queue_job
from test_r3_hybrid_policy import policy, row


@pytest.fixture
def calibration_study(tmp_path):
    from r3_efs.study import Study

    study = Study.__new__(Study)
    study.directory, study.results = tmp_path / "state", tmp_path / "results"
    study.ledger = Ledger(study.directory, "here")
    formal, dev = "a" * 64, "b" * 64
    recipe = dict(model="m", model_binding=formal, development_binding=dev, batch=32, ranks=4)
    study.models = {"m": dict(binding=formal, development_binding=dev)}
    study.decisions = {formal: recipe}
    study.exchange = SimpleNamespace(site=TARGET, assignments={"m": (TARGET, 0)})
    study.terminal, study.seen = set(), {}
    return study, formal, dev, recipe


def test_frozen_recipe_retires_only_abandoned_development_generations(calibration_study):
    from r3_efs.ledger import key

    study, formal, dev, recipe = calibration_study
    now = [0]
    study.ledger.clock = lambda: now[0]
    def claim(binding, point, owner):
        name = f"seg/{binding}/{point}"
        study.seen[key(name)] = name
        return Ledger(study.directory, owner).claim(name, 1)
    dead = claim(dev, "s0-g8r2@2097152", "lost")
    stopped = claim(dev, "s1-g8r2@2097152", "stopped")
    live = claim(dev, "s1-g4r1@2097152", "alive")
    own = claim(dev, "s0-g4r1@2097152", "here")
    production = claim(formal, "s2-g32r4@12582912", "lost")
    prefix = claim(dev, "s1-prefix@1048576", "lost")
    other = claim("c"*64, "s0-g8r2@2097152", "lost")
    put(study.results / "sessions/stopped/status.json", dict(state="stopped"))
    # A proposal in memory, or a decision owned by another shard, cannot release any claim.
    assert study.retire_frozen_calibrations(None) == (set(), {})
    put(study.decision_file(formal), recipe)
    assert study.retire_frozen_calibrations({"other"}) == (set(), {})
    assert study.retire_frozen_calibrations(None) == ({own.token}, {"lost": None, "alive": None})
    assert study.ledger.inspect(stopped.task)[1]["reason"] == "formal_recipe_frozen"
    assert not Ledger(study.directory, "stopped").decide(stopped, "completed", product={"late": True})
    assert study.ledger.inspect(dead.task)[2] == vars(dead)
    now[0] = 119
    assert study.retire_frozen_calibrations(None)[0] == {own.token}
    Ledger(study.directory, "alive").heartbeat()
    now[0] = 120
    for _ in range(2):
        assert study.retire_frozen_calibrations(None) == ({own.token}, {"alive": 1})
        g, record, owner = study.ledger.inspect(dead.task)
        assert g == 2 and owner is None and record["status"] == "released" and record["product"] is None
        assert not (study.ledger.files(dead.task, 2) / "owner.json").exists()
    for c in (live, own, production, prefix, other):
        assert study.ledger.inspect(c.task)[2] == vars(c)


@pytest.mark.parametrize("renews, expected_wait", [(True, 5), (False, 12)])
def test_natural_exit_gives_lost_owner_one_observation_window(calibration_study, monkeypatch, renews, expected_wait):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "pilotlab"))
    from r3_efs import node
    from r3_efs.ledger import key

    now = [0]
    study, formal, dev, recipe = calibration_study
    put(study.decision_file(formal), recipe)
    study.ledger.lease = 12
    study.ledger.clock = lambda: now[0]
    old = Ledger(study.directory, "old")
    task = f"seg/{dev}/s0-g8r2@2097152"
    c = old.claim(task, 1)
    study.seen[key(task)] = task
    old.heartbeat()
    _, observing = study.retire_frozen_calibrations(None)

    def wait(seconds):
        now[0] += seconds
        if renews:
            old.heartbeat()
        return False

    monkeypatch.setattr(node, "time", SimpleNamespace(monotonic=lambda: now[0]))
    node.finish_retirements(study, None, observing, SimpleNamespace(wait=wait))
    assert now[0] == expected_wait
    _, decision, owner = study.ledger.inspect(task)
    if renews:
        assert owner == vars(c) and decision is None
    else:
        assert owner is None and (decision["status"], decision["reason"]) == ("released", "formal_recipe_frozen")


def test_static_retirement_stays_within_restarted_writers_shard(calibration_study):
    from r3_efs.ledger import key

    study, formal, dev, recipe = calibration_study
    study.ledger.static = True
    put(study.decision_file(formal), recipe)
    task = f"seg/{dev}/s0-g8r2@2097152"
    old = Ledger(study.directory, "old", static=True).claim(task, 1)
    study.seen[key(task)] = task
    for selected in (None, {"other"}):
        study.retire_frozen_calibrations(selected)
        assert study.ledger.inspect(task)[2] == vars(old)
    study.retire_frozen_calibrations({"m"})
    assert study.ledger.inspect(task)[1]["reason"] == "formal_recipe_frozen"


def test_frozen_frontier_closes_leftover_follow_without_advancing_its_generation(tmp_path):
    from test_r3_efs_capacity import clients
    from test_r3_efs_exchange import accept
    from tide_calibration_plan import FOLLOW, SCREEN

    writer, peer, _ = clients(tmp_path, smaller=False)
    peer.set_strategy("finish", False, [], 2)
    binding = writer.models["tide-0"]["binding"]
    for seed in (0, 1):
        accept(writer, "tide-0", f"s{seed}-g2r1", SCREEN)
    name = f"seg/{binding}/s0-g2r1@{FOLLOW}"
    old = Ledger(writer.directory, "interrupted")
    claim = old.claim(name, 1)
    put(writer.results / "sessions/interrupted/status.json", dict(state="stopped"))
    selected = {"tide-0"}
    ready = {w["name"] for w in writer.ready(selected)}
    assert writer.decisions[binding]["calibration_endpoint"] is None
    assert ready and all(n.startswith(f"seg/{binding}/s2-") for n in ready)
    assert {w["name"] for w in peer.ready(selected, readonly=True)} == ready
    assert peer.ledger.inspect(name)[2] == vars(claim)
    peer.retire_frozen_calibrations(selected)
    assert not old.decide(claim, "completed", product={"late": True})
    assert {w["name"] for w in writer.ready(selected)} == ready
    assert writer.ledger.inspect(name)[1]["reason"] == "formal_recipe_frozen"
    assert not (writer.ledger.files(name, 2) / "owner.json").exists()


@pytest.mark.parametrize("initial,outcome,transient", [
    ("queued", "cancelled", False), ("running", "completed", False), ("running", "failed", True),
])
def test_owner_waits_for_queue_acknowledgement_after_selection(tmp_path, monkeypatch, initial, outcome, transient):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "pilotlab"))
    from r3_efs import node

    ledger = Ledger(tmp_path / "state", "worker")
    work = dict(npu(2), name="seg/b/s1-g8r2@2097152", kind="segment", case="s1-g8r2",
                limit=2097152, order=0, claim_mode="ready")
    formal = ledger.claim("other-formal", 1)
    policy_mock = SimpleNamespace(config={"sites": {TARGET: {}}}, refresh_evidence=lambda _: None,
                                  work=lambda tasks, *_: tasks)
    queue_state = {"claim": None, "poll": 0, "cancel_at": None, "transient": transient}
    def report():
        queue_state["poll"] += 1
        return inventory()
    def submit(w, c, _commands, boards, *_):
        queue_state["claim"] = c
        return dict(work=w, claim=c, keys=[c.token], port=4000, boards=boards)
    def state():
        sent = queue_state["cancel_at"]
        if sent is not None and queue_state["poll"] >= sent + 2:
            return outcome
        assert ledger.inspect(work["name"])[2] is not None
        return initial
    def cancel(op, token):
        assert op == "cancel" and token == queue_state["claim"].token and queue_state["cancel_at"] is None
        if queue_state["transient"]:
            queue_state["transient"] = False
            raise RuntimeError("cancel not yet acknowledged")
        queue_state["cancel_at"] = queue_state["poll"]
    samples = [dict(rank=r, external_seen=False, max_queue_peers=0, samples=2, missing_process_samples=0)
               for r in range(work["world"])]
    queue = SimpleNamespace(report=report, submit=submit, call=cancel, close=lambda: None,
                            states=lambda _: [state()], receipt=lambda x: dict(state=state(), key=x["claim"].token,
                                                                               rank_observations=samples))
    engine = SimpleNamespace(folder=lambda c: tmp_path / "attempts" / c.token, recovery=lambda _: None,
                             commands=lambda *_: [["true"]]*2, product=lambda *_: {"verified": True})
    study = SimpleNamespace(ledger=ledger, release=tmp_path, results=tmp_path / "results",
                            ready=lambda _: [] if queue_state["claim"] else [work], strategy=lambda: {},
                            execution_policy=policy_mock, capacity_placement=lambda w, *a, **k: (w, None),
                            exchange=SimpleNamespace(site=TARGET, acquire=lambda w, r: ledger.acquire(w["name"], r)),
                            retire_frozen_calibrations=lambda _: ({queue_state["claim"].token} if queue_state["claim"] else set(), {}),
                            finish=lambda: ledger.inspect(work["name"])[1] is not None)
    put(tmp_path / "objects.json", {})
    monkeypatch.setattr(node, "observed_runtime", lambda: node.migration.TARGET)
    monkeypatch.setattr(node, "missing_inputs", lambda *_: [])
    monkeypatch.setattr(node, "Execution", lambda *_, **kw: engine)
    monkeypatch.setattr(node, "Queue", lambda *_: queue)
    monkeypatch.setattr(node, "time", SimpleNamespace(time=time.time, monotonic=lambda: 20 * queue_state["poll"]))
    node.serve(SimpleNamespace(site=TARGET, task=None, idle_exit=1, resume_from=None),
               study, tmp_path, tmp_path, {"release": "e"*64}, None)
    decision = ledger.inspect(work["name"])[1]
    assert queue_state["cancel_at"] is not None
    if outcome == "completed":
        assert decision["status"] == "completed" and decision["product"]["verified"]
    else:
        assert decision["status"] == "released" and decision["reason"] == "formal_recipe_frozen"
        assert decision["product"] is None and not decision["failures"]
    assert ledger.inspect("other-formal")[2] == vars(formal)


def test_busy_instance_leaves_wide_claim_for_free_peer(tmp_path):
    busy, idle = Ledger(tmp_path, "busy"), Ledger(tmp_path, "idle")
    current = npu(1)
    resident = queue_job("long-formal", current, physical=[12])
    report = inventory()
    report["runq_status"]["jobs"] = [resident]
    active = {"formal": local(resident, current)}
    wide = {**npu(4), "claim_mode": "ready"}
    assert offer(npu(4), report, active, {})[1] == "waiting_group"  # 006
    opening = local_group_opening(wide, report, active, {})
    assert opening["when"] > time.time() and opening["boards"] == {20}
    for seconds, admitted in ((5, True), (200, False)):
        filler = dict(npu(1, seconds=seconds), name="other", claim_mode="ready")
        _, group, _ = target_offer(filler, report, active, {}, opening, {})
        assert bool(group) == admitted
    # A longer filler may still use a separate board while the group is assembling.
    report["cards"]["29"] = dict(health="OK", chips={"39": report["cards"]["20"]["chips"]["8"]})
    assert target_offer(filler, report, active, {}, opening, {})[1] == [{"card": 29, "physical": 39}]
    del report["cards"]["29"]
    assert local_group_opening(filler, report, active, {}) is None
    assert offer(wide, report, active, {})[0] is None
    assert offer(wide, inventory(), {}, {})[1] == "ready"
    assert idle.acquire("follow", lambda _: None)[0].generation == 1
    assert busy.acquire("follow", lambda _: None) is None


def test_target_hot_modes_and_actual_requests(tmp_path):
    p = policy()
    p.state, p.models, p.rows = tmp_path, {"m"}, {}
    p.release = tmp_path
    put(tmp_path / "execution-policy.json", p.config)
    p.placement = target_placement.DEFAULT.copy()
    p.reload()
    short = row("short")
    assert p.placement == {"claim": "ready", "sharing": "auto"}
    for mode in target_placement.SHARING_MODES:
        target_placement.settings(tmp_path, dict(claim="ready", sharing=mode))
        p.reload()
        shape = p.resolve(short, TARGET)
        assert shape["claim_mode"] == "ready" and shape["sharing_mode"] == mode
        assert (shape["chip_mode"], shape["share_width"]) == (("exclusive", 1) if mode == "exclusive" else ("shared", 2))
        for restricted in (row("cal", "follow"), row("probe", "screen"), row("held", "confirmation"),
                           row("wide", world=2), {**short, "hours": 3}):
            assert p.resolve(restricted, TARGET)["chip_mode"] == "exclusive"
        env = dict(MAFLOW_WORK=".", MAFLOW_RUN="test", TIDE_EFS_ALLOCATION="x", TIDE_EFS_STATIC="0")
        for size in (1, 4):
            folder = tmp_path / mode / str(size)
            job = {**npu(size), "order": 0, "claim_mode": "ready"}
            group = [{"card": i, "physical": i} for i in range(size)]
            args, _ = submission(tmp_path, job, Claim("cal", 1, "test"), [["true"]]*size, [], folder, env, boards=group)
            assert json.loads(args[args.index("--metadata") + 1]) == dict(tide_claim="ready", start_empty=False, slots=group)
            assert "--reserve-chip" not in args and "--timeout" not in args
    with pytest.raises(ValueError):
        target_placement.settings(tmp_path, dict(claim="invalid", sharing="exclusive"))
    assert target_placement.settings(tmp_path)["claim"] == "ready"


def test_auto_sharing_gives_empty_chips_first_opportunity():
    report = inventory()
    waits = {}
    work = dict(npu(1, "shared", share=2), name="short", claim_mode="ready", sharing_mode="auto")
    occupant = queue_job("short-other", work, physical=[12])
    active = {"short-other": local(occupant, work)}
    report["runq_status"]["jobs"] = [occupant]
    request, slots, _ = target_offer(work, report, active, {}, None, waits)
    assert request["start_empty"] and request["chip_mode"] == "shared" and slots[0]["physical"] != 12
    report["cards"]["20"]["chips"] = {"12": report["cards"]["20"]["chips"]["12"]}
    assert target_offer(work, report, active, {}, None, waits)[1:] == (None, "preferring_idle_chips")
    assert target_offer(work, inventory(), {}, {}, None, {})[1]  # A separate idle instance can claim immediately.
    waits["short"] -= target_placement.PREFER_IDLE_SECONDS + 1
    assert target_offer(work, report, active, {}, None, waits)[1] == [dict(card=20, physical=12)]
    assert target_offer({**work, "sharing_mode": "share-short"}, report, active, {}, None, {})[1]
    occupant["request"]["chip_mode"] = "exclusive"
    assert target_offer(work, report, active, {}, None, waits)[1] is None


def test_peer_samples_match_attempt_rank_and_chip(tmp_path):
    claim = Claim("cal", 2, "instance")
    folder = tmp_path / "attempts" / claim.token
    put(folder / "task.json", dict(world=1, chip_mode="shared"))
    claims = {"cal": dict(owner=claim.owner, generation=2)}
    sample = dict(rank=0, job=8, generation=1, physical_chip=4, samples=5, missing_process_samples=1, max_queue_peers=1)
    receipt = dict(key=claim.token, backend="npu", id=8, generation=1, placements=[{"physical": 4}])
    for changes, expected in (({}, "same_queue_peer_seen"), ({"max_queue_peers": 0}, "no_same_queue_peer_seen"),
                              ({"generation": 2}, "unknown"), ({"missing_process_samples": 5}, "unknown")):
        put(folder / "runq-receipt.json", {**receipt, "rank_observations": [{**sample, **changes}]})
        report = target_placement.claimed_report(claims, tmp_path)
        assert report["requested"] == {"shared": 1} and report[expected] == 1


def test_stopped_old_session_tasks_resume_independently(tmp_path):
    clock = [0]
    former = Ledger(tmp_path, "old", clock=lambda: clock[0])
    former.heartbeat()
    former.claim("formal", 1)
    former.claim("queued-follow", 1)
    idle = [Ledger(tmp_path, name, clock=lambda: clock[0]) for name in ("new-one", "new-two")]
    checkpoint = {"kind": "segment", "record": {"tokens": 1179648}}
    def snapshot(claim):
        return checkpoint if claim.task == "formal" else None
    names = ("formal", "queued-follow")
    for peer, task in zip(idle, names):
        assert peer.acquire(task, snapshot) is None
    clock[0] = 119
    assert idle[0].acquire("formal", snapshot) is None
    clock[0] = 121
    for peer, task in zip(idle, names):
        c, prior = peer.acquire(task, snapshot)
        assert (c.owner, c.generation, prior["status"]) == (peer.owner, 2, "fenced")
        assert prior["recovery"] == (checkpoint if task == "formal" else None)


def bid_for_group(state, name, barrier, result):
    guards = target_placement.GroupGuards(state, name)
    barrier.wait(timeout=10)
    result.put((name, guards.volunteer("gang", 180)))


def test_only_one_busy_controller_protects_and_a_free_controller_can_claim(tmp_path):
    ctx = multiprocessing.get_context("fork")
    barrier, result = ctx.Barrier(3), ctx.Queue()
    processes = [ctx.Process(target=bid_for_group, args=(tmp_path, name, barrier, result)) for name in ("a", "b")]
    for process in processes:
        process.start()
    barrier.wait(timeout=10)
    bids = [result.get(timeout=10) for _ in processes]
    for process in processes:
        process.join(timeout=10)
        assert process.exitcode == 0
    assert sorted(turn or 0 for _, turn in bids) == [0, 1]
    free = Ledger(tmp_path, "already-free")
    assert free.acquire("gang", lambda _: None)[0].owner == "already-free"


def test_guard_transfer_renewal_expiry_and_stale_release(tmp_path):
    now = [0]
    def controller(name):
        return target_placement.GroupGuards(tmp_path, name, clock=lambda: now[0])
    slow, near, other = (controller(name) for name in ("slow", "near", "other"))
    assert slow.volunteer("gang", 1200) == 1
    assert other.volunteer("gang", 1100) is None  # Marginal improvement keeps the incumbent.
    assert near.volunteer("gang", 180) == 2
    slow.release()
    assert other.volunteer("gang", 160) is None
    now[0] = 45
    assert near.volunteer("gang", 135) == 2
    assert other.volunteer("gang", 120) is None
    now[0] = 90
    assert other.volunteer("gang", 120) is None
    now[0] = 106
    assert other.volunteer("gang", 120) == 3  # Same pulse observed unchanged for 61 seconds.
    results = tmp_path / "results"
    sessions = {g.owner: dict(state="running", program_revision="007", last_heartbeat=106) for g in (near, other)}
    for g, turn in ((near, 2), (other, 3)):
        put(results/"sessions"/g.owner/"waiting.json", dict(at=106, items={
            "gang": dict(local_group_turn=turn, local_group_boards=[0, 1, 2, 3], opening_unix=226)}))
    report = target_placement.reported_guards(tmp_path, results, sessions, 106)
    assert [(r["session"], r["turn"]) for r in report] == [("other", 3)]
    near.release()  # A resumed old volunteer cannot erase the current turn.
    assert other.volunteer("new-gang", 100) == 1
    assert near.volunteer("gang", 100) == 5  # Previous task released on changing the protected group.
    assert not target_placement.reported_guards(tmp_path, results, sessions, 106)


@pytest.mark.parametrize("peer_guard", (False, True))
def test_controller_backfills_when_another_instance_is_gathering_the_group(tmp_path, monkeypatch, peer_guard):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "pilotlab"))
    from r3_efs import node

    ledger = Ledger(tmp_path/"state", "busy")
    if peer_guard:
        assert target_placement.GroupGuards(ledger.state, "peer").volunteer("wide", 90) == 1
    work = [dict(npu(n, seconds=seconds), name=name, order=i, claim_mode="ready") for i, (name, n, seconds)
            in enumerate((("already-running", 1, 100), ("wide", 4, 200), ("long-filler", 1, 500)))]
    policy_mock = SimpleNamespace(config={"sites": {TARGET: {}}}, refresh_evidence=lambda _: None, work=lambda tasks,*_: tasks)
    study = SimpleNamespace(ledger=ledger, release=tmp_path, results=tmp_path/"results", ready=lambda _: work,
                            strategy=lambda: {}, execution_policy=policy_mock, capacity_placement=lambda w,*a,**k: (w,None),
                            exchange=SimpleNamespace(acquire=lambda w, recover: ledger.acquire(w["name"], recover)),
                            finish=lambda: False)
    engine = SimpleNamespace(folder=lambda c: tmp_path/"attempts"/c.token, recovery=lambda _: None,
                             commands=lambda w,*_: [["true"]]*w["world"])
    report = inventory()
    submitted = []
    receipts = {}
    def submit(w, c, cmds, boards, *_):
        submitted.append(w["name"])
        row = queue_job(c.token, w, physical=[b["physical"] for b in boards])
        report["runq_status"]["jobs"].append(row)
        receipts[c.token] = {**row, "key": c.token}
        return dict(work=w, claim=c, keys=[c.token], boards=boards, port=4000)
    samples = iter([report, report])
    class EndOfObservations(Exception):
        pass
    def poll():
        try:
            return next(samples)
        except StopIteration:
            raise EndOfObservations
    queue = SimpleNamespace(report=poll, close=lambda: None, states=lambda _: ["running"],
                            receipt=lambda x: receipts[x["claim"].token], submit=submit)
    put(tmp_path/"objects.json", {})
    monkeypatch.setattr(node, "observed_runtime", lambda: node.migration.TARGET)
    monkeypatch.setattr(node, "Execution", lambda *_, **kw: engine)
    monkeypatch.setattr(node, "Queue", lambda *_: queue)
    monkeypatch.setattr(node, "missing_inputs", lambda *_: [])
    with pytest.raises(EndOfObservations):
        node.serve(SimpleNamespace(site="target", task=None, idle_exit=1, resume_from=None),
                   study, tmp_path, tmp_path, {"release":"e"*64}, None)
    assert submitted == (["already-running", "long-filler"] if peer_guard else ["already-running"])
    assert Ledger(ledger.state, "idle").acquire("wide", lambda _: None)[0].generation == 1


@pytest.fixture
def packaged_runq(tmp_path, monkeypatch):
    from r3_c945_job import open_bundle

    release = os.environ.get("TIDE_TEST_C945_BUNDLE")
    if not release:
        pytest.skip("set TIDE_TEST_C945_BUNDLE to an installed 007 current.bundle")
    with open_bundle(Path(release).read_bytes()) as archive:
        archive.extractall(tmp_path, members=[n for n in archive.namelist() if n.startswith("tools/runq/")])
    location = tmp_path / "tools/runq"
    monkeypatch.syspath_prepend(str(location))
    # Other suites use the independently installed executor in this interpreter.
    # A sys.path change alone would silently exercise that cached implementation.
    def loaded():
        return [k for k in sys.modules if k == "runqlib" or k.startswith("runqlib.")]

    original = {k: sys.modules.pop(k) for k in loaded()}
    try:
        yield location
    finally:
        for key in loaded():
            del sys.modules[key]
        sys.modules.update(original)


def test_packaged_runq_only_grants_offered_chips_and_expires_before_launch(tmp_path, packaged_runq):
    from runqlib import cli, placement, store
    assert Path(cli.__file__).is_relative_to(packaged_runq)
    from r3_efs.target_placement import RETURN_REASON
    public = (tmp_path/"tools/runq/runqlib/admission.py").is_file()
    if public:
        from runqlib.admission import RETURN_REASON

    root = tmp_path / "queue"
    db = store.connect(root)
    parser = cli.parser("en")
    now = time.time()
    cards = {}
    for i in range(4):
        chip = dict(board=i, physical=i, chip=0, logic=i, health="OK", core=0, used=0, total=64*2**20, processes=[])
        cards[str(i)] = dict(chip, card=i, scope="allocation", chips={str(i): chip},process_table_observed=True)
    samples = [dict(cards=cards, at=now, boot="test")]
    def submit(name, slots, mode="exclusive", empty=False):
        meta = dict(tide_claim="ready", slots=[dict(card=i, physical=i) for i in slots], start_empty=empty)
        options = ["--metadata",json.dumps(meta)]
        if public:
            from runqlib.admission import CAPABILITIES
            work = {**npu(len(slots),mode,share=2 if mode=="shared" else 1),"order":0,
                    "claim_mode":"ready","start_empty":empty}
            env = dict(MAFLOW_WORK=".",MAFLOW_RUN="fixture",TIDE_EFS_ALLOCATION="one",TIDE_EFS_STATIC="0")
            actual,_ = submission(tmp_path,work,Claim(name,1,"fixture"),[["true"]]*len(slots),[],tmp_path/name,
                                  env,boards=meta["slots"],resource_protocol=3,capabilities=CAPABILITIES)
            options = ["--admission",actual[actual.index("--admission")+1]]
        args = parser.parse_args(["submit", "--key", name, "--backend", "npu", "--threads", "1",
                                  "--ram-mib", "1", "--hbm-mib", "4", "--chips", str(len(slots)),
                                  "--chip-mode", mode, "--max-chip-workers", "2" if mode == "shared" else "1",
                                  *options, "--", "/bin/true"])
        return cli.submit_args(db, root, args)
    def get(job):
        return store.lookup(db, job)
    def place():
        placement.place(db, root, samples)

    resident = submit("existing", [0], "shared", empty=True)
    db.executemany("INSERT INTO leases(card,role,state,created,acquired,trigger_job,grant) VALUES(?,'auto','held',?,?,?,'null')",
                   [(i, now, now, resident) for i in range(4)])
    place()
    assert get(resident)["state"] == "reserved"
    db.execute("UPDATE jobs SET state='running', started=?, requested=? WHERE id=?", (now, now - 120, resident))
    wide = submit("gang", [0, 1, 2, 3])
    clean = submit("prefer-empty", [0], "shared", empty=True)
    place()
    assert get(wide)["state"] == get(clean)["state"] == "queued"
    assert not store.setting(db, "chip_reservations", []) and not store.setting(db, "host_reservation", None)
    together = submit("share-now", [0], "shared")
    separate = submit("pair", [1, 3])
    place()
    for job, chips in ((together, [0]), (separate, [1, 3])):
        assert get(job)["state"] == "reserved"
        assert sorted(p["physical"] for p in json.loads(get(job)["command"])["placements"]) == chips
    db.execute("UPDATE jobs SET requested=? WHERE id IN (?,?,?)", (now - 100, wide, clean, separate))
    place()
    assert get(wide)["state"] == get(clean)["state"] == "cancelled" and get(wide)["reason"] == RETURN_REASON
    assert get(separate)["state"] == "reserved" and get(resident)["state"] == "running"


def test_ungranted_attempt_returns_to_peer_with_original_recovery(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "pilotlab"))
    from r3_efs import node

    ledger = Ledger(tmp_path / "state", "first")
    old = ledger.claim("cal", 1)
    prior = {"kind": "segment", "record": {"tokens": 1179648}}
    ledger.decide(old, "released", recovery=prior, failures=1)
    formal = ledger.claim("other-formal", 1)
    work = dict(npu(2), name="cal", order=0, claim_mode="ready")
    folder = lambda c: tmp_path / "attempts" / c.token
    engine = SimpleNamespace(folder=folder, recovery=lambda _: None, commands=lambda *_: [["true"]]*2)
    policy_mock = SimpleNamespace(config={"sites": {TARGET: {}}}, refresh_evidence=lambda _: None,
                                  work=lambda tasks, *_: tasks, work_settings=lambda *_: {})
    study = SimpleNamespace(ledger=ledger, release=tmp_path, results=tmp_path / "results",
                            ready=lambda _: [work], strategy=lambda: {}, execution_policy=policy_mock,
                            capacity_placement=lambda w, *a, **k: (w, None),
                            exchange=SimpleNamespace(acquire=lambda w, recover: ledger.acquire(w["name"], recover)),
                            finish=lambda: ledger.inspect("cal")[0] == 3)
    put(tmp_path / "objects.json", {})
    queue = SimpleNamespace(report=inventory, close=lambda: None, states=lambda _: ["cancelled"],
                            receipt=lambda x: dict(key=x["claim"].token, state="cancelled", reason=target_placement.RETURN_REASON),
                            submit=lambda w,c,cmd,b,*_: dict(work=w, claim=c, keys=[c.token], boards=b, port=4000))
    monkeypatch.setattr(node, "observed_runtime", lambda: node.migration.TARGET)
    monkeypatch.setattr(node, "Execution", lambda *_, **kw: engine)
    monkeypatch.setattr(node, "Queue", lambda *_: queue)
    monkeypatch.setattr(node, "missing_inputs", lambda *_: [])
    node.serve(SimpleNamespace(site="target", task=None, idle_exit=1, resume_from=None),
               study, tmp_path, tmp_path, {"release": "e"*64}, None)
    next_claim, previous = Ledger(ledger.state, "free-peer").acquire("cal", lambda _: None)
    assert (next_claim.generation, previous["status"], previous["recovery"], previous["failures"]) == (3, "released", prior, 1)
    assert ledger.inspect("other-formal")[2] == vars(formal)

def test_resource_protocol_three_carries_actual_offered_slots(tmp_path):
    env = dict(MAFLOW_WORK=".",MAFLOW_RUN="fixture",TIDE_EFS_ALLOCATION="one",TIDE_EFS_STATIC="0")
    job = {**npu(2),"order":0,"claim_mode":"ready","start_empty":True}
    caps = ["physical_slots","rank_order","queue_seconds","start_empty","observed_process_table"]
    group = [dict(card=5,physical=20),dict(card=1,physical=12)]
    args,_ = submission(tmp_path,job,Claim("cal",2,"test"),[["true"]]*2,[],tmp_path/"v3",env,
                        boards=group,resource_protocol=3,capabilities=caps)
    rule = json.loads(args[args.index("--admission")+1])
    assert rule == dict(slots=[[5,20],[1,12]],rank_order="slots",queue_seconds=60,
                        start_empty=True,observed_process_table=True)
    with pytest.raises(ValueError,match="准入能力"):
        submission(tmp_path,job,Claim("cal",2,"test"),[["true"]]*2,[],tmp_path/"v3",env,
                   boards=group,resource_protocol=3,capabilities=["physical_slots"])

def test_only_project_ready_recipes_enter_the_replay():
    from r3_efs.planning import runq_frontier
    item = dict(task="seg/a",model="model",family="mixed",stage="screen",seed=3,batch=32,target_tokens=900,
                state="ready",assigned_site="target",request_threads=4,request_ram_mib=1024,request_hbm_mib=4000,
                ranks=4,chip_mode="exclusive",expected_seconds=80)
    result = runq_frontier([item,dict(item,task="waiting",state="waiting")],1.5)
    assert result["simulation_only"] and [t["id"] for t in result["tasks"]]==["seg/a"]
    assert result["tasks"][0]["variants"][0]["chips"]==4
