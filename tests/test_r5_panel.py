"""Portable R5 panels, including read-only viewing before a program upgrade."""

import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
import zipfile

import pytest

from scripts import tide_now
from scripts.build_r4_site import field_installer
from scripts.remote_site import panel_table, research_groups


SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
CAP = dict(events=3, tasks=2, accepted=1, exhausted=0)


def publish(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))


@pytest.fixture
def site(tmp_path):
    root = tmp_path / "mount alias"
    state = root / "data/state"
    now = time.time()
    publish(root / "locations.json", dict(state="data/state"))
    publish(root / "base/inputs/research.json", dict(design=dict(questions={"A": "稠密对照", "B": "局部"})))
    publish(state / "coordinator-brief.json", dict(sampled_at=now, recent_nodes=16, visible_chips=128,
            idle_chips=5, total=552, counts=dict(accepted=184, running=91)))
    publish(state / "authority/status.json", dict(at=now, seq=200, revision=17, dispatch=dict(
            active=1, outcomes_15m=dict(start=21), lost_sessions_5m=2)))
    publish(state / "site-brief.json", dict(at=now, revision=5, capacity=CAP, research={
        "A/*": dict(accepted=18, total=81, targets=96*2**20, accepted_tokens=12*2**20, running=2),
        "A/probe": dict(accepted=2, total=2),
        "B/*": dict(accepted=4, total=116, running=90, claimed=2, handover=1),
        "中文组/*": dict(accepted=3, total=1085, running=100),
        "mix/*": dict(total=24),
    }))
    publish(state / "authority/research-progress.json", dict(revision=5, at=now, board={
        "A": dict(accepted=2, total=48, through=4, next="12", missing=31),
        "B": dict(accepted=48, total=48, through=24),
        "mix": dict(accepted=0, total=24, through=0, next="1", missing=9),
    }, detail={"mix": {"短 s1": {"sequential": 4, "mix4": "撤"},
                        "long-model s2": {"sequential": 12, "mix1": 24, "mix4": 96}}}))
    return root, state


def test_width_and_continuation(capsys, monkeypatch):
    assert panel_table.width("Ａ卡A\u0301") == 5
    monkeypatch.setenv("COLUMNS", "15")
    panel_table.table([("组", "个数", "详细进度"), ("AB", 10, "完成"), ("甲", 1, "等待")], right=(1,))
    assert capsys.readouterr().out.splitlines() == [
        "组 个数", "  详细进度", "AB   10", "  完成", "甲    1", "  等待"]


@pytest.mark.parametrize("columns", [80, 120])
def test_aligned_tables_and_unchanged_json(site, capsys, monkeypatch, columns):
    root, state = site
    monkeypatch.setenv("COLUMNS", str(columns))
    # Daily panels only use published summaries, even if OOMs were reported.
    monkeypatch.setattr(Path, "iterdir", lambda self: pytest.fail(str(self)))
    tide_now.summary(state)
    now = capsys.readouterr().out.splitlines()
    offsets = [panel_table.width(row[:row.index(key)]) for row, key in
               zip(now, ("r17", "实例", "在途", "OOM"))]
    assert len(set(offsets)) == 1
    assert "OOM 3 次" in now[-1] and "涉及 2 项" in now[-1] and "当前显存阻塞 0 项" in now[-1]
    research_groups.display(root, state, None, False)
    lines = capsys.readouterr().out.splitlines()
    counts = [row for row in lines if "/* " in row]
    assert len(counts) == 4
    assert len(set(map(panel_table.width, counts))) == 1
    assert all(panel_table.width(row) <= columns and row == row.rstrip() for row in counts)
    assert any("4/116" in row and row.split()[2:4] == ["90", "3"] for row in counts)
    for name in ("A", "B", "mix"):
        research_groups.display(root, state, name, False)
        text = capsys.readouterr().out
        assert "全站显存" in text and "其中已接受 1 项" in text and "当前显存阻塞 0 项" in text
        if name == "A":
            assert "--at-mi 4" in text and "B/*" not in text
        if name == "mix":
            assert "sequential" in text and "短 s1" in text
            pair = [row for row in text.splitlines() if row.startswith(("短 ", "long-model"))]
            assert pair[0].split()[-3:] == ["12", "24", "96"]
            assert pair[1].split()[-3:] == ["4", "-", "撤"]
            assert panel_table.width(pair[0]) == panel_table.width(pair[1])
    research_groups.display(root, state, "A", True)
    obj = json.loads(capsys.readouterr().out)
    assert obj["capacity"] == CAP and obj["milestones"]["A"]["through"] == 4
    assert set(obj["counts"]) == {"A/*", "A/probe"}


def test_oom_per_generation_and_partial_index(site, capsys):
    _, state = site
    for name, status, count in (("x", "running", 2), ("y", "accepted", 1), ("retry", "pending", 0)):
        digest = hashlib.sha256(name.encode()).hexdigest()
        # Multiple rank logs and a manually retried task must not increase the count.
        for rank in (0, 1):
            publish(state / "errors" / digest / f"1-r{rank}.json", {"category": "OOM"})
        idx = dict(task=name, generation=4, revision=9, state=status)
        publish(state / "view/tasks" / (digest + ".json"), idx)
        publish(state / "transitions" / (digest + ".9"), dict(idx, variant="trial-2",
                capacity_failures=[dict(generation=g+1, kind="oom", variant=f"trial-{g}") for g in range(count)]))
    research_groups.display_oom(state, True)
    data = json.loads(capsys.readouterr().out)
    assert data["counts_match"] and data["unreadable"] == 0
    assert [(r["code"], r["events"], r["last_generation"]) for r in data["rows"]] == [("x", 2, 2), ("y", 1, 1)]
    research_groups.display_oom(state, False)
    lines = capsys.readouterr().out.splitlines()
    assert "trial-1" in lines[2] and "运行" in lines[2] and "trial-2" in lines[2]
    assert "已接受" in lines[3] and lines[3].endswith("-")
    publish(state / "view/tasks" / (digest + ".json"), dict(idx, task="other"))
    (state / "transitions" / (hashlib.sha256(b"x").hexdigest() + ".9")).unlink()
    research_groups.display_oom(state, False)
    text = capsys.readouterr().out
    assert "核对不完整" in text and "未能核对 2 个索引" in text


def test_installer_read_only_views(site, tmp_path):
    root, state = site
    program = tmp_path / "program.pyz"
    identity = dict(batch="tide-r5-example", base="frozen", implementation="unchanged")
    publish(root / "current/identity.json", dict(identity, revision=17))
    with zipfile.ZipFile(program, "w") as archive:
        archive.writestr("site-release.json", json.dumps(dict(identity, revision=18)))
        for name in ("research_groups", "r5_groups", "task_codes", "panel_table"):
            archive.write(SCRIPTS / "remote_site" / (name + ".py"), "payload/" + name + ".py")
    bundle = tmp_path / "field.pyz"
    service = b"def manage(*a, **k): raise AssertionError('service')\ninstall_tools = manage\n"
    field_installer(bundle, program, (SCRIPTS / "r4_field_install.py").read_bytes(), service, b"",
                    extras={"tide-now.py": (SCRIPTS / "tide_now.py").read_bytes()})

    def snapshot():
        return {p: p.stat().st_mtime_ns for p in root.rglob("*")}

    def call(*args, ok=True):
        p = subprocess.run([sys.executable, "-I", bundle, *args, "--root", root],
                           cwd=tmp_path, text=True, capture_output=True, timeout=10)
        assert (p.returncode == 0) == ok, p.stderr
        assert "AssertionError" not in p.stderr
        return p.stdout if ok else p.stderr

    before = snapshot()
    assert "全站显存" in call("now")
    assert "组/阶段" in call("groups")
    assert "A/*" in call("group", "A")
    assert json.loads(call("oom", "--json"))["counts_match"] is False
    call("group", ok=False)
    call("groups", "--repair-permissions", ok=False)
    call("wrong", ok=False)
    call("--watch", "10", ok=False)
    assert before == snapshot()
    publish(root / "current/identity.json", dict(identity, base="other"))
    assert "不符" in call("groups", ok=False)
