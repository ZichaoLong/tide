import hashlib
import io
import json
import os
from pathlib import Path
import re
import sys
import zipfile
from textwrap import dedent
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import tide_status as view
from r3_efs.ledger import Ledger, bind, publish
from test_r3_efs_checkpoints import shared, writer  # noqa: F401 — shared pytest fixture
from tide_efs_checkpoints import work_dirs


@pytest.mark.parametrize("endpoint, expected", [
    ({"tokens": 12582912}, "已验收训练终点  12,582,912 token"),
    ({}, "完成裁决未记录有效的训练终点 token 数"),
])
def test_task_reads_training_endpoint_from_the_completed_generation(shared, monkeypatch, capsys, endpoint, expected):
    task = f"seg/{'b' * 64}/s2-g32r4@12582912"
    ledger = Ledger(shared.state, "worker")
    ledger.decide(ledger.claim(task, 1), "fenced", reason="lost_owner")
    ledger.decide(ledger.claim(task, 2), "completed", product={"endpoint": endpoint})
    monkeypatch.setattr(view, "checkpoint_reader", lambda _: (shared, work_dirs))
    monkeypatch.setattr(view, "task_labels", lambda *_: {})
    data = {"blocked": {}, "task": dict(task=task, model="checkerboard", ranks=4, decision="completed")}
    args = SimpleNamespace(root=shared.root, generation=None)
    view.task(data, args)
    assert expected in capsys.readouterr().out
    args.generation = 1
    view.task(data, args)
    assert "训练终点" not in capsys.readouterr().out


def test_task_uses_the_installed_checkpoint_reader_for_private_generations(shared, monkeypatch, capsys):
    root = shared.root.parent.parent
    scripts = Path(view.__file__).parent
    (root / "job.py").write_bytes((scripts / "r3_c945_job.py").read_bytes())
    store = root / ".tide-program"
    store.mkdir()
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as archive:
        archive.write(scripts / "tide_efs_checkpoints.py", "checkpoints.py")
    body = buf.getvalue()
    (store / "current.bundle").write_bytes(hashlib.sha256(body).hexdigest().encode() + b"\n" + body)
    task = f"seg/{'b' * 64}/s2-g8r2@12582912"
    original = Ledger(shared.state, "legacy-worker")
    original.decide(original.claim(task, 1), "released", reason="allocation stopped")
    private = Ledger(shared.state / "k1-005", "private-worker")
    current = private.claim(task, 1)
    private.decide(current, "completed", product={"endpoint": {"tokens": 12582912}})
    monkeypatch.setattr(view, "task_labels", lambda *_: {})
    args = SimpleNamespace(root=root, generation=None, run_dir=shared.root, state_dir=shared.state,
                           checkpoint_dir=shared.cp, results_dir=shared.results, object_dir=None)
    data = {"blocked": {}, "task": dict(task=task, model="k1", ranks=2, decision="completed", runq={"key": current.token})}
    view.task(data, args)
    report = capsys.readouterr().out
    assert "private-worker" in report and "已验收训练终点  12,582,912 token" in report
    assert "legacy-worker" not in report
    args.generation = 1
    view.task(data, args)
    assert "已验收训练终点  12,582,912 token" in capsys.readouterr().out
    del data["task"]["runq"]
    view.task(data, args)
    report = capsys.readouterr().out
    assert "主账本 · 第 1 代 · 已释放" in report and "K1 账本 · 第 1 代 · 完成" in report


def test_running_and_task_distinguish_ledger_claims_from_live_receipts(shared, monkeypatch, capsys):
    root = shared.root.parent.parent
    binding = "b" * 64
    model = "checkerboard"
    bind(root / view.RELEASE / "study.json", {"models": {model: {"binding": binding}}})
    bind(shared.state / "decisions" / (binding + ".json"),
         dict(model=model, model_binding=binding, development_binding=binding, batch=32, ranks=4))
    data = {"claimed": {}, "sessions": {}, "blocked": {}}
    def claim(case, owner, session, heartbeat, queued, stamp, *, wrong_key=False, generation=1):
        name = f"seg/{binding}/{case}"
        ledger = Ledger(shared.state, owner)
        if generation == 2:
            old = Ledger(shared.state, "initial")
            old.decide(old.claim(name, 1), "fenced", reason="lost_owner")
        c = ledger.claim(name, generation)
        data["claimed"][name] = dict(owner=owner, generation=generation)
        data["sessions"][owner] = dict(allocation=f"job-{owner}", program_revision="007", drain_requested=True)
        bind(shared.state / "sessions" / (owner + ".json"), dict(owner=owner, seq=1, at=heartbeat))
        bind(shared.results / "sessions" / owner / "status.json", dict(state=session, at=heartbeat))
        bind(shared.cp / "attempts" / c.token / "runq-receipt.json",
             dict(key="earlier-generation" if wrong_key else c.token, state=queued, at=stamp))
        return name
    stopped = claim("s1-g8r2@2097152", "stopped", "stopped", 995, "queued", 400)
    stale = claim("s0-g8r2@2097152", "stale", "running", 400, "running", 405)
    old_receipt = claim("s1-g4r1@2097152", "oldreceipt", "running", 999, "running", 500)
    queued = claim("s2-prefix@1048576", "queued", "running", 999, "queued", 405)
    wrong = claim("s0-prefix@1048576", "wrong", "running", 990, "running", 999, wrong_key=True)
    live = claim("s2-g32r4@12582912", "live", "running", 995, "running", 990, generation=2)
    finishing = claim("s0-g4r1@2097152", "finishing", "running", 995, "running", 990)
    monkeypatch.setattr(view.time, "time", lambda: 1000)
    monkeypatch.setattr(view, "checkpoint_reader", lambda _: (shared, work_dirs))
    monkeypatch.setattr(view, "task_labels", lambda *_: {})
    args = SimpleNamespace(root=root, all_claims=False, limit=0, generation=None, observe=None)
    view.running(data, args)
    report = capsys.readouterr().out
    assert "近期执行中 2 项 · 账本认领 7 项" in report and live in report and finishing in report
    assert all(n not in report for n in (stopped, stale, old_receipt, queued, wrong))
    args.all_claims = True
    view.running(data, args)
    report = capsys.readouterr().out
    assert all(n in report for n in data["claimed"])
    assert "持有会话已退出" in report and "缺少近期会话心跳" in report and "队列回执身份待核对" in report
    assert "缺少近期执行回执" in report and report.count("正式配方已冻结 32/4") == 4
    for name, label in ((stopped, "持有会话已退出"), (live, view.LIVE)):
        holder = data["claimed"][name]
        data["task"] = dict(task=name, model=model, ranks=2, claim=holder, generation=holder["generation"])
        view.task(data, args)
        report = capsys.readouterr().out
        assert f"执行状态  {label}" in report and f"会话 {holder['owner']}" in report
        assert ("此校准不再派发" in report) == (name == stopped)
    assert all(not attempt.decision for attempt in shared.attempts(stopped))
    dead_owner = Ledger(shared.state, "stopped")
    dead_owner.decide(dead_owner.claim(stopped, 1), "released", reason="formal_recipe_frozen")
    data["task"] = dict(task=stopped, model=model, ranks=2, generation=2, claim=None, decision="released",
                        waiting={"reason": "ready"}, waits_by_session={"old": {"reason": "waiting_for_wider_instance"}})
    view.task(data, args)
    report = capsys.readouterr().out
    assert "1 已关闭（配方已冻结）" in report and "此校准不再派发" in report
    assert "下一认领代次" not in report and "已就绪" not in report and "等待单个实例" not in report


@pytest.mark.parametrize("event,label", [
    ("both", view.LIVE), ("heartbeat", "缺少近期执行回执"), ("receipt", "缺少近期会话心跳"),
    ("progress", "观察期内训练有进展 · 缺少近期会话心跳"), ("other-key", "队列回执身份待核对"),
    ("handover", "查询期间该代已裁决"),
])
def test_observe_compares_same_generation_despite_clock_offset(shared, monkeypatch, capsys, event, label):
    task, folder, _, _ = writer(shared, "claimed")
    ledger = Ledger(shared.state, "worker1")
    claim = ledger.claim(task, 1)
    beat = shared.state / "sessions/worker1.json"
    receipt = shared.cp / "attempts" / claim.token / "runq-receipt.json"
    progress = folder.parent / "progress-0.json"
    bind(beat, dict(owner="worker1", seq=30, at=850))
    bind(receipt, dict(key=claim.token, state="running", at=851))
    bind(progress, dict(case="s0-g16r2", rank=0, tokens=32))
    now = [1000]
    def wait(seconds):
        assert seconds == 30
        now[0] += seconds
        if event in ("both", "heartbeat", "other-key", "handover"):
            publish(beat, dict(owner="worker1", seq=33, at=880), replace=True)
        if event in ("both", "receipt", "other-key", "handover"):
            key = "another-rank-group" if event == "other-key" else claim.token
            publish(receipt, dict(key=key, state="running", at=881), replace=True)
        if event == "handover":
            ledger.decide(claim, "fenced", reason="lost_owner")
            Ledger(shared.state, "worker2").claim(task, 2)
        if event in ("both", "progress", "handover"):
            publish(progress, dict(case="s0-g16r2", rank=0, tokens=48), replace=True)
    monkeypatch.setattr(view.time, "sleep", wait)
    monkeypatch.setattr(view.time, "time", lambda: now[0])
    monkeypatch.setattr(view, "checkpoint_reader", lambda _: (shared, work_dirs))
    monkeypatch.setattr(view, "task_labels", lambda *_: {})
    data = dict(claimed={task: dict(owner="worker1", generation=1, target_tokens=128)}, sessions={})
    args = SimpleNamespace(root=shared.root, all_claims=False, observe=30, limit=0)
    view.running(data, args)
    text = capsys.readouterr().out
    assert f"已核实近期执行中 {int(event == 'both')} 项" in text and label + " ·" in text
    assert ("推进 16" in text) == (event in ("both", "progress"))
    if event == "both":
        assert "心跳序号 30 → 33" in text and "同代执行回执有更新" in text and "心跳 150 秒前" in text


def test_current_errors_and_historical_generation_use_the_right_rank(shared, monkeypatch, capsys):
    task, _, _, _ = writer(shared, "claimed")
    ledger = Ledger(shared.state, "worker1")
    first = ledger.claim(task, 1)
    ledger.decide(first, "retry", reason="previous attempt failed")
    current = ledger.claim(task, 2)
    prior = list(shared.attempts(task))[0]
    attempt = shared.cp / "attempts" / current.token
    work = dict(prior.work(), backend="npu", hbm_mib=8192, chip_mode="shared")
    bind(attempt / "task.json", work)
    bind(attempt / "runq-receipt.json", dict(
        reason="rank 1 exited 1", rc=1, state="failed", id=17, generation=1,
        placements=[dict(physical=2), dict(physical=7)],
        rank_observations=[
            dict(job=17, generation=1, rank=0, physical_chip=2, samples=2, missing_process_samples=2,
                 peak_hbm_bytes=2**30, external_seen=0, max_queue_peers=0),
            dict(job=17, generation=1, rank=1, physical_chip=7, samples=3, missing_process_samples=1,
                 peak_hbm_bytes=14*2**30, external_seen=1, max_queue_peers=0),
        ],
    ))
    bind(attempt / "hbm-rank-0.json", dict(rank=0, physical=2, allocated_bytes=3 * 2**30, reserved_bytes=4 * 2**30))
    bind(attempt / "hbm-rank-1.json", dict(rank=1, physical=9, allocated_bytes=55 * 2**30, reserved_bytes=56 * 2**30))
    out = attempt / "models" / work["binding"] / "out" / work["case"]
    bind(out / "failure-g1-r0.json", {"trace": "ValueError: stale trace"})
    bind(out / "failure-g2-r1.json", {"trace": "torch.OutOfMemoryError: NPU out of memory. Tried to allocate "
          "2.58 GiB (NPU 0; 61.27 GiB total capacity; 42.31 GiB already allocated; "
          "2.03 GiB free; 57.95 GiB reserved in total by PyTorch)."})
    (attempt / "rank-0.log").write_text("RuntimeError: HCCL peer disconnected\n")
    ledger.decide(current, "blocked", reason="runq rank state ['failed']", failures=2)
    args = SimpleNamespace(limit=10)
    monkeypatch.setattr(view, "checkpoint_reader", lambda _: (shared, work_dirs))
    data = {"blocked": {task: "runq rank state ['failed']"}, "sessions": {}, "models_requiring_review": {}}
    view.errors(data, args)
    report = capsys.readouterr().out
    for wanted in ("第 2 代", "每卡预约 8.00 GiB", "rank 1 异常  NPU 显存分配失败", "当时空闲 2.03 GiB",
                   "本次申请 2.58 GiB", "采样峰值 14.00 GiB", "采样峰值 未知", "rank 0 异常  RuntimeError: HCCL",
                   "已分配 3.00 GiB · 已保留 4.00 GiB", "hbm-rank-1.json 的 rank 或物理卡号无法对应"):
        assert wanted in report
    assert "stale trace" not in report and "previous attempt failed" not in report and "56.00 GiB" not in report
    ledger.retry_blocked(task, 2)
    view.errors(data, args)  # The snapshot predates authorization, the detail read follows it.
    report = capsys.readouterr().out
    assert "状态已变化" in report and "本次申请" not in report
    view.history(args)
    assert "历史异常与中断 2 次，涉及 1 项任务" in capsys.readouterr().out


def test_non_device_errors_keep_the_exception_and_never_report_an_allocator_oom(tmp_path, capsys):
    attempt = SimpleNamespace(directory=tmp_path, owner={"generation": 2})
    (tmp_path / "rank-0.log").write_text("During startup: NPU out of memory warning\nMemoryError: host allocation failed\n")
    (tmp_path / "rank-1.log").write_text("RuntimeError: call aclnnEmbedding failed error code 561103\n"
            "The json configuration file of operator aclnnEmbedding_1_GatherV2AiCore cannot be found.\n")
    view.show_logs(attempt, tmp_path)
    report = capsys.readouterr().out
    assert "host allocation failed" in report and "aclnnEmbedding_1_GatherV2AiCore cannot be found" in report
    assert "NPU 显存分配失败" not in report and "本次申请" not in report


def test_waiting_and_stale_sessions_are_not_runtime_failures(monkeypatch, capsys):
    monkeypatch.setattr(view.time, "time", lambda: 1000)
    fresh = dict(state="running", at=960, last_heartbeat=995, healthy_chips=4)
    sessions = {"new": fresh, "stale": {**fresh, "at": 500}, "draining": {**fresh, "drain_requested": True},
                "gone": {"state": "stopped", "reason": "idle_no_admissible_task"}}
    data = dict(sessions=sessions, claimed={}, blocked={}, models_requiring_review={}, exchange={"owned_models": 3},
                decisions=1, new_formals=1, confirmations=0, draining=False, final_published=False,
                placement_waits={"waiting_for_chip_group_hbm_or_host": 7})
    view.jobs(data, 0)
    jobs = capsys.readouterr().out
    assert "近期在线且允许接单 1 个 · 其中零认领 1 个" in jobs and "读数过期" in jobs
    assert "已请求排空" in jobs and "持续没有可接任务" in jobs
    view.overview(data)
    summary = capsys.readouterr().out
    assert "当前阻塞 0 项" in summary and "等待派发  7 项" in summary and "显存分配失败" not in summary
    data["site_capacity"] = dict(observed_instances_by_healthy_chips={}, total_observed_healthy_chips=0, unobserved_instances=1)
    view.overview(data)
    summary = capsys.readouterr().out
    assert "本次无有效容量样本" in summary and "0 张健康卡" not in summary
    data["site_capacity"]["observed_instances_by_healthy_chips"] = {"0": 1}
    view.overview(data)
    assert "已观测 0 张健康卡" in capsys.readouterr().out


def test_query_uses_read_only_actions_and_supports_relocated_directories(tmp_path, capsys):
    root = tmp_path / "mount with spaces"
    run = root / view.RUN
    run.mkdir(parents=True)
    (run / "manifest.json").write_text("{}")
    job = root / "job.py"
    job.write_text(dedent("""\
        import json
        from pathlib import Path
        import sys
        run = Path(__file__).parent / "runs/r3-ab-v6"
        assert sys.argv[1:] == ["--run-dir", str(run), "--checkpoint-dir", "separate weights", "--checkpoints", "usage"]
        keys = ("frozen_inputs", "run_objects", "attempt_tensors", "attempt_other")
        print(json.dumps(dict(storage={k: dict(files=1, allocated_bytes=4096) for k in keys},
                              frozen_inputs_visible=True, checkpoint_filesystem_available_bytes=2**30)))
    """))
    view.main(["storage", "--root", str(root), "--checkpoint-dir", "separate weights"])
    report = capsys.readouterr().out
    assert "4.00 KiB" in report and "文件系统可用  1.00 GiB" in report


def io_receipt(name, at, world):
    tokens = 1179648
    identity = dict(plan="p", case="screen", tokens=tokens, steps=32, rank=0, world=world, job="1", allocation="a")
    selected = dict(identity, at=at - 10, elapsed_seconds=10100, selection={"seconds": 20})
    done = dict(identity, at=at, elapsed_seconds=10110, executed_train_tokens=131072,
                efs_timing=dict(begin=tokens - 131072, end=tokens, measured_to=tokens, seconds=70))
    records = {f"selection-{tokens}.json": selected, f"done-{tokens}-0.json": done}
    endpoint = dict(tokens=tokens, world=world, model=name, case="screen", checkpoints=[{"sha256": "e"*64}]*world)
    binding = hashlib.sha256(name.encode()).hexdigest()
    return dict(task=f"seg/{binding}/screen@{tokens}", generation=1,
                product=dict(attempt=name, records=records, endpoint=endpoint))


def test_io_uses_local_accepted_endpoints_and_paired_rank_seconds(shared, capsys, monkeypatch):
    now = view.time.time()
    one = io_receipt("one", now-60, 1)
    four = io_receipt("four", now-120, 4)
    done = four["product"]["records"]["done-1179648-0.json"]
    done["elapsed_seconds"] += 30
    partial = io_receipt("partial", now-180, 2)
    partial["product"]["records"]["done-1179648-0.json"]["executed_train_tokens"] = 512
    old = io_receipt("old", now-2400, 1)
    old_records = old["product"]["records"]
    old_records["done-0.json"] = old_records.pop("done-1179648-0.json")
    for folder, name, rec in (("accepted", "a", one), ("k1-005/accepted", "b", four),
                              ("accepted", "c", partial), ("accepted", "d", old),
                              ("accepted", "duplicate", four),
                              ("accepted", "imported", {"task": "seg/imported", "product": {"records": {}}}),
                              ("accepted", "confirmation", {"task": "held/eval", "product": {}})):
        bind(shared.results / folder / (name + ".json"), rec)
    (shared.cp / "objects").mkdir(exist_ok=True)
    (shared.cp / "objects" / ("e"*64)).write_bytes(b"0123456789")
    monkeypatch.setattr(view, "checkpoint_reader", lambda args: (shared, work_dirs))
    view.checkpoint_io(SimpleNamespace(minutes=30, limit=1))
    report = capsys.readouterr().out
    assert "最近 30 分钟  3 个训练端点" in report and "此前 30 分钟  1 个训练端点" in report
    assert "可算占比 2 组" in report and "训练 56.5% · 评估 16.1% · 检查点收尾 27.4%" in report
    assert "收尾 40.00 秒" in report and "整组 40 B · four screen" in report
    assert "训练窗 70.0 秒" in report
    done["job"] = "different-attempt"
    with pytest.raises(ValueError, match="同一进程"):
        view.endpoint_io(four)


def test_nfs_uses_exact_mount_and_renders_interval_deltas_without_io(tmp_path, monkeypatch, capsys):
    mount = tmp_path / "mount with spaces"
    mount.mkdir()
    dev = mount.stat().st_dev
    encoded = str(mount).replace(" ", r"\040")
    mountinfo = f"18 1 {os.major(dev)}:{os.minor(dev)} / {encoded} rw - nfs4 host:/volume rw\n"
    stats = ("device other mounted on / with fstype nfs statvers=1.1\n"
             f"device host:/volume mounted on {encoded} with fstype nfs4 statvers=1.1\n"
             " bytes: 0 0 0 0 1048576 0 0 0\n READ: 5 5 0 0 0 1 4 6 0\n"
             " WRITE: 2 2 0 0 0 1 3 6 0\n COMMIT: 0 0 0 0 0 0 0 0 0\n"
             "device none mounted on /other with fstype overlay\n READ: 999 999 0 0 0 0 0 0 0\n")
    snapshots = iter([stats, stats.replace("1048576 0", "5242880 0").replace("5 5 0 0 0 1 4 6", "7 7 0 0 0 3 12 18")])
    monkeypatch.setattr(Path, "read_text", lambda p: mountinfo if p.name == "mountinfo" else next(snapshots))
    monkeypatch.setattr(view.time, "sleep", lambda _: None)
    ticks = iter([100, 102])
    monkeypatch.setattr(view.time, "monotonic", lambda: next(ticks))
    view.client_io(mount, interval=2, count=1)
    output = capsys.readouterr().out
    assert re.search(r"READ\s+2\.00\s+1\.0\s+1\.00\s+4\.00\s+6\.00", output)
    assert re.search(r"WRITE\s+0\.00\s+0\.0\s+—\s+—\s+—", output)
    monkeypatch.setattr(Path, "read_text", lambda p: mountinfo.replace(" nfs4 ", " overlay "))
    with pytest.raises(ValueError, match="overlay"):
        view.nfs_snapshot(mount)


def test_formal_io_estimate_requires_previous_boundary_from_the_same_attempt(tmp_path):
    receipt = io_receipt("formal", 1500, 4)
    binding = receipt["task"].split("/")[1]
    directory = tmp_path / "attempts" / "formal" / "models" / binding / "out" / "screen"
    saved = directory / "checkpoints" / "g1-t1048576-r0.pt"
    previous = dict(tokens=1048576, case="screen", plan="p", elapsed_seconds=9920,
                    ranks=[dict(path=str(saved), generation=1)])
    directory.mkdir(parents=True)
    manifest = directory / "resume-previous.json"
    manifest.write_text(json.dumps(previous))
    assert view.prior_window_seconds(tmp_path, receipt) == 160  # 10100 - 9920 - 20 s of evaluation
    previous["ranks"][0]["path"] = str(saved).replace("/formal/", "/predecessor/")
    manifest.write_text(json.dumps(previous))
    assert view.prior_window_seconds(tmp_path, receipt) is None
