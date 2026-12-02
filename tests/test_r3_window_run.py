"""Exercise the local-window controller offline with no accelerator or account submission."""

from pathlib import Path
import sys
import time
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import r3_window_run as w


def row(name, ranks, priority, tier="primary", deps=()):
    return dict(
        id=name,
        mode="anchor" if tier == "anchor" else "screen",
        model=name,
        binding="fake",
        case="s0",
        seed=1,
        start_tokens=4,
        target_tokens=16,
        eval_tokens=8,
        train_tps=2,
        eval_tps=4,
        batch=4,
        ranks=ranks,
        threads_per_rank=2,
        ram_mib_per_rank=128,
        hbm_mib_per_rank=16,
        dependencies=list(deps),
        priority=priority,
        optional=tier != "primary",
        tier=tier,
        expected_seconds=10,
    )


def fixture(tmp, monkeypatch, *, max_hours=None):
    release = tmp / "release"
    objects = tmp / "objects"
    root = tmp / "run"
    release.mkdir()
    objects.mkdir()
    w.write(release / "release.json", {"v": 5})
    plan = tmp / "matrix.json"
    tasks = [
        row("D256-K", 4, 1),
        row("K8-s0", 1, 2),
        row("K8-s1", 1, 3),
        row("X-s0", 1, 4),
        row("X-s1", 1, 5),
        row("upgrade", 1, 10, "upgrade"),
        row("anchor", 1, 11, "anchor", ["upgrade"]),
    ]
    w.write(
        plan,
        dict(
            tasks=tasks,
            stop_condition="selected_tasks_terminal",
            review_after_seconds=86400,
            source_release=w.sha(release / "release.json"),
            image_config=w.IMAGE_ID,
            objects={},
        ),
    )
    args = SimpleNamespace(
        run_dir=root,
        release=release,
        plan=plan,
        objects=objects,
        devices="7,0,9,2,12,4,10,5",
        include_optional=False,
        max_hours=max_hours,
    )
    monkeypatch.setattr(w, "pinned_image", lambda: w.IMAGE_ID)
    monkeypatch.setattr(w, "service", lambda *_: "test.service")
    monkeypatch.setattr(w, "storage", lambda root: [{"available_bytes": 2**40}])
    w.start(args)
    return root, args, w.load(root / "window-state.json"), tasks


def test_422_admission_and_selection(tmp_path, monkeypatch):
    root, args, cfg, rows = fixture(tmp_path, monkeypatch)
    free = dict.fromkeys(cfg["devices"], 64)
    assert w.assignment({r["id"]: r for r in rows}, {}, free, False) == [
        ("D256-K", [7, 0, 9, 2]),
        ("K8-s0", [12]),
        ("K8-s1", [4]),
        ("X-s0", [10]),
        ("X-s1", [5]),
    ]
    inv = {
        str(d): {"health": "OK", "total": 64 << 20, "used": 0, "processes": []} for d in [*cfg["devices"], 99]
    }
    inv["7"]["processes"] = [{"pid": 4}]
    assert set(w.available(cfg, inv, dict(cards={"5": {"active_workers": 1}}), [4])) == {0, 2, 9, 10, 12}
    assert w.start(args)["deadline"] == cfg["deadline"]
    assert w.select(root, "optional", "on")["tasks"]["anchor"]["state"] == "disabled"
    assert w.select(root, "optional", "off")["tasks"]["upgrade"]["state"] == "disabled"
    enabled = w.select(root, "anchor", "anchor")
    assert enabled["tasks"]["upgrade"]["state"] == "pending"
    assert enabled["deadline"] == cfg["deadline"] and enabled["enabled_anchors"] == ["anchor"]
    assert w.select(root, "optional", "off")["tasks"]["upgrade"]["state"] == "pending"
    args.devices = "0,1,2,3,4,5,6,7"
    with pytest.raises(ValueError, match="identity"):
        w.start(args)


@pytest.mark.parametrize("max_hours", [None, 72.0])
def test_time_policy_reaches_service_and_rank_and_survives_resume(tmp_path, monkeypatch, max_hours):
    service = w.service
    root, args, cfg, rows = fixture(tmp_path, monkeypatch, max_hours=max_hours)
    calls = []

    def command(argv, *, check=True):
        calls.append(list(map(str, argv)))
        return SimpleNamespace(returncode=1 if "is-active" in argv else 0, stdout="Slice=background.slice")

    monkeypatch.setattr(w, "command", command)
    service(root, cfg)
    timers = [c for c in calls if any(arg.startswith("--on-calendar=") for arg in c)]
    assert len(timers) == int(max_hours is not None)
    assert any("background.slice" in " ".join(c) for c in calls)
    later = cfg["started"] + 61 * 3600
    monkeypatch.setattr(w.time, "time", lambda: later)
    args.max_hours = None
    assert w.start(args)["deadline"] == cfg["deadline"]
    status = w.status(root)
    assert status["elapsed_hours"] == 61
    assert status["remaining_window_hours"] == (None if max_hours is None else 11)
    attempt = {"task": rows[0]["id"], "generation": 1, "devices": cfg["devices"][:4]}
    submit = w.submit_args(root, cfg, rows[0], attempt, 0, later)
    if max_hours is None:
        assert "--timeout" not in submit and status["remaining_window_chip_hours"] is None
    else:
        assert cfg["deadline"] == cfg["started"] + 72 * 3600
        assert submit[submit.index("--timeout") + 1] == str(11 * 3600 - 1)
    with pytest.raises(ValueError, match="no explicit deadline"):
        w.terminate(root, "expired")
    args.max_hours = 50
    with pytest.raises(ValueError, match="first start"):
        w.start(args)
    args.max_hours = None
    if cfg["deadline"] is not None:
        monkeypatch.setattr(w.time, "time", lambda: cfg["deadline"] + 1)
        with pytest.raises(ValueError, match="elapsed"):
            w.start(args)


@pytest.mark.parametrize("hours", [0, -1, float("inf"), float("nan")])
def test_invalid_hard_limit_never_creates_a_run(tmp_path, monkeypatch, hours):
    with pytest.raises(ValueError, match="positive finite"):
        fixture(tmp_path, monkeypatch, max_hours=hours)
    assert not (tmp_path / "run").exists()


def test_no_limit_dispatches_past_sixty_hours_and_exits_at_completion(tmp_path, monkeypatch):
    root, _, cfg, rows = fixture(tmp_path, monkeypatch)
    now = cfg["started"] + 65 * 3600
    monkeypatch.setattr(w.time, "time", lambda: now)
    free = {str(d): dict(health="OK", total=64 << 20, used=0, processes=[]) for d in cfg["devices"]}
    queue = dict(jobs=[], cards={}, available_threads=96, available_ram_bytes=1 << 40, limits={"ram": None})

    def read_queue(op):
        return queue if op == "status" else {"cards": free}

    assert w.cycle(root, read_queue=read_queue)
    controller = w.load(root / "controller.json")
    assert len(controller["tasks"]) == 5
    assert all(a["gate_deadline"] == now + w.BARRIER_TIMEOUT for a in controller["tasks"].values())
    controller["tasks"] = {r["id"]: {"state": "accepted"} for r in rows if not r["optional"]}
    w.write(root / "controller.json", controller)
    assert not w.cycle(root, read_queue=read_queue)
    assert w.status(root)["state"] == "completed"
    controller["tasks"]["D256-K"] = {"state": "failed"}
    w.write(root / "controller.json", controller)
    assert not w.cycle(root, read_queue=read_queue)
    assert w.status(root)["state"] == "blocked"


@pytest.mark.parametrize("total,expected", [(8, "blocked"), (64, "running"), (0, "running")])
def test_wait_for_other_jobs_but_exit_for_an_impossible_group(tmp_path, monkeypatch, total, expected):
    root, _, cfg, rows = fixture(tmp_path, monkeypatch)
    hw = {
        str(d): dict(health="OK", total=total << 20, used=total << 20, processes=[{"pid": 7}])
        for d in cfg["devices"]
    }
    queue = dict(jobs=[], cards={}, available_threads=96, available_ram_bytes=1 << 40, limits={"ram": None})
    keep = w.cycle(root, read_queue=lambda op: queue if op == "status" else {"cards": hw})
    assert keep == (expected == "running")
    status = w.status(root)
    assert status["state"] == expected
    if not keep:
        assert "physical capacity" in status["tasks"][rows[0]["id"]]["admission"]["reason"]


def test_default_window_can_pause_and_resume_after_sixty_hours(tmp_path, monkeypatch):
    root, args, cfg, _ = fixture(tmp_path, monkeypatch)
    now = cfg["started"] + 62 * 3600
    monkeypatch.setattr(w.time, "time", lambda: now)
    real_cycle = w.cycle
    monkeypatch.setattr(w, "cycle", lambda path: real_cycle(path, read_queue=lambda op: {"jobs": []}))
    stopped = w.terminate(root, "paused")
    assert stopped["state"] == "paused" and stopped["deadline"] is None
    assert w.load(root / "window-state.json")["pause_until"] == now + 45
    resumed = w.start(args)
    assert resumed["started"] == cfg["started"] and resumed["deadline"] is None
    assert not w.load(root / "window-state.json")["paused"]


def test_attempt_publication_barrier_deadline_cleanup(tmp_path, monkeypatch):
    root, args, cfg, rows = fixture(tmp_path, monkeypatch, max_hours=72)
    hw = {str(i): {"health": "OK", "total": 64 << 20, "used": 0, "processes": []} for i in cfg["devices"]}
    foreign = {"job_key": "some-other-batch", "id": 980, "state": "running"}
    accepted = {}
    calls = []
    gone = []

    def runq(op, *params):
        calls.append((op, params))
        if op == "status":
            return {
                "jobs": [foreign, *accepted.values()],
                "cards": {},
                "available_threads": 96,
                "available_ram_bytes": 1 << 40,
                "limits": {"ram": None},
            }
        if op == "devices":
            return {"cards": hw}
        if op == "submit":
            args = list(params)
            k = args[args.index("--key") + 1]
            i = len(accepted) + 1
            assert k not in accepted
            accepted[k] = dict(job_key=k, id=i, state="running")
            return {"id": i}
        if op == "cancel":
            accepted[params[0]]["state"] = "cancelled"
            return {}
        return accepted[params[0]]

    monkeypatch.setattr(w, "runq", runq)
    monkeypatch.setattr(w, "remove_container", lambda k, cfg: gone.append(k))
    monkeypatch.setattr(w, "observations", lambda *_: None)
    assert w.cycle(root, read_queue=runq)
    tasks = w.load(root / "controller.json")["tasks"]
    assert len(tasks) == 5
    assert w.cycle(root, read_queue=runq) and len(accepted) == 8
    for a in tasks.values():
        for rank, dev in enumerate(a["devices"]):
            k = w.name_for(cfg, a, rank)
            d = w.folder(root, a["task"], a["generation"])
            w.write(d / f"ready-{rank}.json", {"physical": dev, "key": k, "runq_id": str(accepted[k]["id"])})
    assert w.cycle(root, read_queue=runq) and len(accepted) == 8
    a = tasks["D256-K"]
    grp = w.load(w.folder(root, "D256-K", 1) / "go.json")
    assert len(grp["account_ids"]) == 4
    more = w.submit_args(root, cfg, rows[0], a, 0, cfg["deadline"] - 10)
    assert more[more.index("--timeout") + 1] == "9"
    assert more[more.index("--target") + 1] == "npu:7"
    assert more[more.index("--chip-mode") + 1] == "exclusive"
    cfg.update(paused=True)
    w.write(root / "window-state.json", cfg)
    assert not w.cycle(root, read_queue=runq)
    assert set(gone) == set(accepted)
    assert foreign["state"] == "running"
    assert all(r["state"] == "cancelled" for r in accepted.values())
    assert not w.cycle(root, read_queue=runq) and len(gone) == 8


def test_mask_mounts_and_container_cleanup_are_scoped(tmp_path, monkeypatch):
    root, args, cfg, tasks = fixture(tmp_path, monkeypatch)
    monkeypatch.setenv("RUNQ_JOB_ID", "81")
    a = {"devices": [7, 0, 9, 2], "task": "D256-K", "generation": 1, "port": 12000}
    cmd = w.create_args(root, cfg, a, 2, tasks[0])
    string = " ".join(cmd)
    assert "src=/dev/davinci9,dst=/dev/davinci9" in string and "src=/dev/davinci0," not in string
    assert "RUNQ_WORLD_SIZE=4" in cmd and "RUNQ_RANK=2" in cmd and "RUNQ_PHYSICAL_CHIP=9" in cmd
    assert "ASCEND_VISIBLE_DEVICES=9" in cmd and "RUNQ_DEVICE=npu:0" in cmd
    assert w.IMAGE_ID in cmd and "host" in cmd and "--privileged" not in cmd
    monkeypatch.setattr(
        w, "docker_info", lambda *args: {"Id": "unrelated", "Config": {"Labels": {"tide.window": "other"}}}
    )
    with pytest.raises(ValueError, match="ownership"):
        w.remove_container("fake", cfg)


def test_group_namespace_tickets_and_peer_failure(tmp_path, monkeypatch):
    root, _, cfg, rows = fixture(tmp_path, monkeypatch)
    monkeypatch.setenv("RUNQ_JOB_ID", "100")
    task = rows[0]
    a = dict(task=task["id"], generation=2, port=12000, devices=[7, 0, 9, 2],
             group_container=True, launcher_revision="f" * 64)
    d = w.folder(root, a["task"], 2)
    for rank, dev in enumerate(a["devices"]):
        w.write(d / f"ready-{rank}.json", dict(key=w.name_for(cfg, a, rank), physical=dev, runq_id=str(100 + rank)))
    cmd = w.create_args(root, cfg, a, 0, task)
    assert "_group" in cmd and str(root / "code" / a["launcher_revision"] / "r3_window_run.py") in cmd
    nodes = [field.split(",")[1] for field in cmd if field.startswith("type=bind,src=/dev/davinci")]
    assert set(nodes) == {*(f"src=/dev/davinci{i}" for i in a["devices"]), "src=/dev/davinci_manager"}
    calls = []

    class Process:
        def __init__(self, argv, *, env, **kw):
            rank = len(calls)
            calls.append(env)
            assert argv[-1] == str(rank) and "_inside" in argv and a["launcher_revision"] in argv[2]
            self.returncode = 17 if rank == 2 else None

        def poll(self):
            return self.returncode

        def kill(self):
            self.returncode = -9

        def wait(self):
            return self.returncode

    monkeypatch.setattr(w.subprocess, "Popen", Process)
    assert w.container_group(root, cfg, a, task) == 17
    assert [(v["RUNQ_JOB_ID"], v["RUNQ_PHYSICAL_CHIP"], v["RUNQ_RANK"]) for v in calls] == [
        (str(100 + i), str(dev), str(i)) for i, dev in enumerate(a["devices"])
    ]
    assert all(v["RUNQ_DEVICE"] == "npu:0" and v["RUNQ_WORLD_SIZE"] == "4" for v in calls)
    assert w.load(d / "group-rank-exits.json") == dict(returncodes=[-9, -9, 17, -9], first_failed_ranks=[2])
    (d / "rank-2.log").write_text("HcclAllgather: Ipc open notify failed, retCode=0x7020004\n")
    evidence = w.rank_failure(root, task, a, [dict(state="running")] * 4)
    assert len(evidence) == 1 and evidence[0]["first_failed_in_group"] and "0x7020004" in evidence[0]["hccl_ipc_evidence"]


def test_hot_upgrade_preserves_tickets_and_rolls_back(tmp_path, monkeypatch):
    root, _, cfg, rows = fixture(tmp_path, monkeypatch)
    task = rows[0]
    ticket = dict(task=task["id"], generation=1, devices=cfg["devices"][:4], state="running")
    path = w.folder(root, task["id"], 1) / "attempt.json"
    w.write(path, ticket)
    w.write(root / "controller.json", dict(state="running", tasks={task["id"]: ticket}))
    source = tmp_path / "source"
    w.shutil.copytree(root / "code", source)
    with (source / "r3_window_run.py").open("a") as out:
        out.write("\n# launcher revision\n")
    monkeypatch.setattr(w, "HERE", source)
    calls = []
    monkeypatch.setattr(w, "command", lambda argv, **_: (calls.append(tuple(argv)) or SimpleNamespace(returncode=0)))
    def service(_, rec):
        if rec.get("launcher_revision"):
            raise RuntimeError("unavailable")
        calls.append("restored")
    monkeypatch.setattr(w, "service", service)
    with pytest.raises(RuntimeError, match="unavailable"):
        w.upgrade_launcher(root)
    assert calls[-1] == "restored" and w.load(root / "window-state.json") == cfg
    monkeypatch.setattr(w, "service", lambda *args: calls.append("started"))
    rev = w.upgrade_launcher(root)["launcher_revision"]
    assert calls[-1] == "started" and w.code_dir(root, w.load(path)) == root / "code"
    assert w.sha(root / "code/r3_window_run.py") == cfg["source"]["r3_window_run.py"]
    assert w.sha(root / "code" / rev / "r3_window_run.py") == rev
    assert w.load(path) == ticket
    assert w.upgrade_launcher(root)["previous_revision"] == rev and calls.count("started") == 1
    w.write(root / "window-state.json", dict(cfg, paused=True))
    w.upgrade_launcher(root)
    assert calls.count("started") == 1
    (source / "r3_window_worker.py").write_text("# new science\n")
    with pytest.raises(ValueError, match="training"):
        w.upgrade_launcher(root)


def test_rootless_sampling_and_cross_generation_time(tmp_path, monkeypatch):
    root, _, cfg, rows = fixture(tmp_path, monkeypatch)
    job = dict(rows[0], ranks=2)
    a = dict(task=job["id"], generation=2, devices=[7, 2], group_container=True, begin_tokens=job["start_tokens"])
    name = w.name_for(cfg, a, 0)
    cid = "e" * 64
    calls = []
    def inspect(argv, **kwargs):
        calls.append(argv)
        return SimpleNamespace(returncode=0, stdout=f"{cid} 101 {cfg['window']} {name}")
    monkeypatch.setattr(w, "command", inspect)
    monkeypatch.setattr(w, "process_cgroups", lambda pid: {cid} if int(pid) in (101, 555, 556) else {"foreign"})
    inv = {str(d): dict(processes=[dict(pid=555 + i, bytes=(100 + i) << 20)]) for i, d in enumerate(a["devices"])}
    d = w.folder(root, job["id"], 2)
    w.write(d / "attempt.json", a)
    prior = root / "jobs" / job["id"] / "generations/1/models" / job["binding"] / "out" / job["case"]
    prior.mkdir(parents=True)
    w.observations(root, cfg, a, inv)
    assert len(calls) == 1 and w.timing_placement(root, job, a)["status"] == "sampled_exclusive"
    assert w.timing_placement(root, job, dict(a, begin_tokens=job["start_tokens"] + 1))["status"] == "unverified"
    w.write(prior / "resume.json", dict(ranks=[dict(window_usage=dict(task=job["id"], seconds=1))]))
    assert w.timing_placement(root, job, a)["status"] == "unverified"
    inv["2"]["processes"].append(dict(pid=99999, bytes=20))
    w.observations(root, cfg, a, inv)
    assert w.timing_placement(root, job, a)["status"] == "interference"
    monkeypatch.setattr(w, "process_cgroups", lambda pid: None)
    w.observations(root, cfg, a, inv)
    assert w.load(d / "coverage.json")["ranks"]["1"]["unknown"] == 1


def test_future_group_uses_live_completion_and_released_hbm(tmp_path):
    now = time.time()
    rows = {r["id"]: r for r in [row("pair", 2, 1), row("short", 1, 2), row("active", 1, 3)]}
    rows["pair"]["hbm_mib_per_rank"] = 48
    rows["active"]["expected_seconds"] = 1000
    a = dict(task="active", state="running", devices=[2], started=now-24, generation=2, begin_tokens=4)
    w.write(tmp_path / "jobs/active/progress.json", dict(generation=2, tokens=16, at=now))
    finish = w.running_finishes(tmp_path, rows, [a], now)
    assert finish["active"] == now + 2
    inv = {"2": dict(hbm_headroom_mib=40, total_hbm_mib=64)}
    assert not w.assignment(rows, {"active": a}, {7: 55}, False, inventory=inv, finishes=finish)
    inv["2"]["total_hbm_mib"] = 32
    assert w.assignment(rows, {"active": a}, {7: 55}, False, inventory=inv, finishes=finish) == [("short", [7])]


def test_progress_forecast_and_backfill(tmp_path, monkeypatch):
    root, args, cfg, rows = fixture(tmp_path, monkeypatch)
    now = time.time()
    state = {
        "D256-K": {
            "state": "running",
            "started": now - 2,
            "begin_tokens": 4,
            "generation": 1,
            "devices": [7, 0, 9, 2],
        }
    }
    w.write(root / "controller.json", {"state": "running", "observed": now, "tasks": state})
    w.write(root / "jobs/D256-K/progress.json", dict(tokens=8, generation=1))
    status = w.status(root)
    obs = status["tasks"]["D256-K"]
    assert obs["est_basis"].startswith("live") and 1.8 < obs["train_tokens_per_second"] < 2.1
    assert obs["phase"] == "training"
    w.write(root / "jobs/D256-K/progress.json", dict(tokens=16, generation=1, at=now - 3))
    finalizing = w.status(root)["tasks"]["D256-K"]
    assert finalizing["phase"] == "evaluation_or_finalization" and finalizing["est_remaining_seconds"] == 0
    w.write(root / "jobs/D256-K/progress.json", dict(tokens=16, state="completed", generation=1, at=now))
    closing = w.status(root)["tasks"]["D256-K"]
    assert closing["phase"] == "awaiting_account_receipts" and closing["est_remaining_seconds"] == 0
    assert status["review_after"] == cfg["started"] + 86400 and status["remaining_window_hours"] is None
    other = [
        row("wide", 4, 1),
        dict(row("short", 1, 2), expected_seconds=2),
        dict(row("slow", 1, 3), expected_seconds=200),
    ]
    tasks = {r["id"]: r for r in rows + other}
    active = {"D256-K": state["D256-K"]}
    for r in rows[1:]:
        active[r["id"]] = {"state": "accepted"}
    assert w.assignment(tasks, active, {12: 64, 4: 64, 5: 64}, False) == [("short", [12])]


def test_dependency_failure_sleeps_and_retry_wakes_the_window(tmp_path, monkeypatch):
    root, _, cfg, rows = fixture(tmp_path, monkeypatch)
    tasks = {r["id"]: {"state": "accepted"} for r in rows[:5]}
    tasks["upgrade"] = {"generation": 1, "state": "failed", "reason": "out of memory"}
    cfg["enabled_tasks"] = ["upgrade", "anchor"]
    w.write(root / "window-state.json", cfg)
    w.write(root / "controller.json", dict(tasks=tasks, state="running", observed=time.time()))
    assert not w.cycle(root, read_queue=lambda op: {"jobs": []})
    result = w.status(root)
    assert result["state"] == "blocked"
    assert result["tasks"]["anchor"]["admission"] == {
        "reason": "failed prerequisites",
        "dependencies": ["upgrade"],
    }
    assert result["tasks"]["D256-K"]["receipt_error"]
    result = w.select(root, "retry", "upgrade")
    assert result["tasks"]["anchor"]["admission"] == {
        "reason": "waiting for prerequisites",
        "dependencies": ["upgrade"],
    }


def test_capacity_waits_and_real_oom_evidence(tmp_path, monkeypatch):
    root, _, cfg, rows = fixture(tmp_path, monkeypatch)
    cfg["devices"] = [1, 4, 6, 9, 10, 11, 12, 15]
    inv = {str(d): dict(health="OK", processes=[], total=32 << 20, used=20 << 20) for d in cfg["devices"]}
    inv["4"]["processes"] = [{"pid": 12345}]
    _, sample = w.inventory_snapshot(cfg, inv, dict(cards={}), {9}, 45, 800 << 20, 99)
    assert sample["devices"]["4"]["state"] == "occupied outside this window"
    assert sample["devices"]["9"]["state"] == "window allocation"
    assert (
        w.admission_reason(rows[0], {}, {}, sample)["reason"] == "insufficient sampled HBM headroom per rank"
    )
    high = dict(rows[0], hbm_mib_per_rank=35)
    assert "physical capacity" in w.admission_reason(high, {}, {}, sample)["reason"]
    busy = {str(i): dict(state="running", devices=[i]) for i in (1, 6, 10, 11)}
    assert "full group" in w.admission_reason(rows[0], busy, {}, sample)["reason"]
    d = w.folder(root, rows[0]["id"], 1)
    w.write(d / "attempt.json", {})
    (d / "rank-0.log").write_text("RuntimeError: NPU out of memory while allocating 30 MiB\n")
    seen = [dict(state="failed", rc=1), dict(state="failed", rc=137), dict(state="completed")]
    details = w.rank_failure(root, rows[0], dict(generation=1, devices=[1, 4, 6, 9]), seen)
    assert "NPU out of memory" in details[0]["oom_evidence"] and "oom_evidence" not in details[1]
    w.write(d / "container-1.json", dict(oom_killed=True))
    assert (
        w.rank_failure(root, rows[0], dict(generation=1, devices=[1, 4, 6, 9]), seen)[1]["oom_evidence"]
        == "Docker OOMKilled"
    )


def test_retry_retains_earlier_result_and_accepts_tokenless_pause(tmp_path, monkeypatch):
    root, _, cfg, rows = fixture(tmp_path, monkeypatch)
    name = rows[0]["id"]
    d = w.folder(root, name, 1)
    w.write(d / "attempt.json", {"generation": 1})
    result_path = root / "jobs" / name / "result.json"
    w.write(result_path, {"run_generation": 1})
    digest = w.sha(result_path)
    w.write(result_path.parent / "progress.json", {"state": "paused", "generation": 1})
    assert w.status(root)["tasks"][name]["progress"]["state"] == "paused"
    w.preserve_unaccepted_result(root, name, 1)
    assert not result_path.exists() and w.sha(d / ("unaccepted-result-" + digest + ".json")) == digest


def test_last_barrier_rechecks_all_grants_and_soft_stop_keeps_a_retry(tmp_path, monkeypatch):
    root, _, cfg, rows = fixture(tmp_path, monkeypatch, max_hours=72)
    row = rows[0]
    attempt = dict(
        task=row["id"],
        generation=1,
        devices=cfg["devices"][:4],
        state="reserving",
        gate_deadline=time.time() + 180,
    )
    d = w.folder(root, row["id"], 1)
    jobs = {}
    cards = {}
    finishes = []
    monkeypatch.setattr(w, "finish_attempt", lambda *args: finishes.append(args[-1]))
    for i, dev in enumerate(attempt["devices"]):
        key = w.name_for(cfg, attempt, i)
        jobs[key] = dict(id=i, job_key=key, state="running")
        w.write(d / f"ready-{i}.json", dict(physical=dev, key=key, runq_id=str(i)))
        cards[str(dev)] = dict(total=128 << 20, used=8 << 20, health="OK", processes=[])
    cards[str(attempt["devices"][0])]["processes"] = [dict(pid=123)]
    w.advance(root, cfg, row, attempt, jobs, time.time(), lambda: cards)
    assert attempt["state"] == "retry" and not (d / "go.json").exists()
    assert w.load(d / "admission.json")["ranks"][str(attempt["devices"][0])]["processes"] == 1
    w.write(d / "go.json", dict(account_ids=[0, 1, 2, 3], devices=attempt["devices"]))
    for job in jobs.values():
        job["state"] = "completed"
    w.write(root / "jobs" / row["id"] / "progress.json", dict(generation=1, state="paused"))
    w.advance(root, cfg, row, attempt, jobs, cfg["deadline"] - 10, lambda: {})
    assert finishes[-1] == "checkpoint saved before pause"
    assert attempt["state"] == "retry" and attempt["after"] == cfg["deadline"]
