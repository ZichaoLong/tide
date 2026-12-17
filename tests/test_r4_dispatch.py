"""Soft advice and operator evidence. No hardware or site required."""
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/remote_site"))
import pace
import r4_dispatch as dispatch
sys.path.pop(0)


def descriptor(model, stage="exploration24"):
    case = dict(model_id=model, start_tokens=100, target_tokens=1100, update_tokens=10,
                corpus="fineweb", precision="fp32", sequence_length=10,
                microbatch_rows=1, evaluation_tokens=100)
    return dict(metadata=dict(r4=dict(model_id=model, stage=stage, case=case)),
                variants=[dict(id="npu4", seconds=500)])


DESIGN = dict(fixed_groups={"scale": ["A", "B"]}, development_pools=[],
              budget_edges=[10, 20], bins={"b0-tide": ["A"]})


def test_stage_gate_and_parent_offset():
    tasks = {k: descriptor(k) for k in ("A", "B")}
    states = {"A": dict(state="accepted"), "B": dict(state="running", generation=3, variant="npu4")}
    hints = dispatch.summarize(tasks, states, DESIGN, {("B", 3): (600, 5)})
    assert hints["B"] == dict(fraction=.5, remaining_s=100, basis="live", unlock=1, conditional_s=500)
    states["B"].update(generation=4, checkpoint={"step": 30})
    hints = dispatch.summarize(tasks, states, DESIGN, {("B", 3): (600, 5)})
    assert hints["B"]["basis"] == "declared" and hints["B"]["fraction"] == .2
    assert "A" not in hints


def test_same_shape_only():
    tasks = {k: descriptor("M") for k in ("a", "b")}
    states = dict(a=dict(state="accepted", variant="npu4", observations=[
        dict(coverage="complete", seconds=40, phase="execution")]))
    assert dispatch.summarize(tasks, states, DESIGN, {})["b"]["remaining_s"] == 40
    tasks["b"]["metadata"]["r4"]["case"]["corpus"] = "wikitext"
    assert dispatch.summarize(tasks, states, DESIGN, {})["b"]["remaining_s"] == 500


def publish(path, **values):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(values))


def test_matched_ack_rejects_another_generation(tmp_path, capsys):
    def row(task, state, at, **values):
        return dict(task=task, state=state, generation=1, at=at, owner="host", priority=True, **values)
    a = [row("new", "handover", 12, victims={"old": 1}), row("new", "claimed", 78), row("new", "running", 85)]
    b = [row("old", "running", 4), row("old", "pending", 66)]
    ack = pace.attempt(tmp_path, b[0]) / "yield-ack.json"
    app = pace.attempt(tmp_path, a[0]) / "application-r0.json"
    with pace.ThreadPoolExecutor(2) as pool:
        for generation in (2, 1):
            publish(ack, request=dict(task="new", generation=generation, owner="host", borrower_generation=1))
            publish(app, task="new", generation=generation, rank=0)
            pace.flow([a, b], 0, tmp_path, pool)
            out = capsys.readouterr().out
            assert "匹配全组保存" + str(int(generation == 1)) in out
            assert "见应用" + str(int(generation == 1)) in out
            assert "19/19s" in out


def test_sampling_is_bounded_and_rotates(tmp_path):
    class Source:
        def attempt(self, head):
            return tmp_path / head["task"]
    publish(tmp_path / "base/inputs/research.json", design=DESIGN)
    h = dispatch.Hints(Source(), tmp_path)
    tasks = {f"B{i:03}": descriptor(f"B{i:03}") for i in range(200)}
    states = {k: dict(task=k, generation=1, state="running", variant="npu4") for k in tasks}
    try:
        seen = set()
        for i in range(4):
            h(tasks, states, i*15)
            assert len(h.futures) <= 64
            seen.update(h.futures)
            for future in h.futures.values():
                future.result()
        assert len(seen) == 200
    finally:
        h.close()


def test_progress_during_scan_and_changed_generation(tmp_path, capsys):
    row = dict(task="wide", revision=3, generation=2, state="running")
    publish(pace.attempt(tmp_path, row) / "progress-r0.json", step=10, at=time.time())
    publish(tmp_path / "view/tasks" / (pace.digest("wide")+".json"), **dict(row, generation=3))
    with pace.ThreadPoolExecutor(2) as pool:
        before = pace.live_progress([row], tmp_path, pool, time.time()-120)
        pace.check_move(tmp_path, [row], tmp_path, pool, before, time.monotonic(), 0)
    out = capsys.readouterr().out
    assert "扫描期间更新1" in out and "同代步号增长0" in out and "已换代或离开运行1" in out
