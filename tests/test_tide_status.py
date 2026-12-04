from pathlib import Path
import sys
from textwrap import dedent
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import tide_status as view
from r3_efs.ledger import Ledger, bind
from test_r3_efs_checkpoints import shared, writer  # noqa: F401 — shared pytest fixture
from tide_efs_checkpoints import work_dirs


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
