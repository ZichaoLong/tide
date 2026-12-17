import json
from scripts import tide_now as now


def publish(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def test_summary_uses_published_samples_only(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(now.time, "time", lambda: 1000)
    publish(tmp_path/"authority/status.json", dict(seq=247, at=982, revision=9,
            dispatch=dict(active=1, outcomes_15m=dict(start=2), lost_sessions_5m=0)))
    status = dict(total=1154, sampled_at=970, idle_chips=22, visible_chips=384,
                  recent_nodes=48, counts=dict(accepted=462, running=208))
    for sample, action in [(status, "继续观察"), (dict(status, sampled_at=100), "简报较旧"),
                           (dict(status, counts={"blocked": 1}), "查看 job.py errors"),
                           (dict(status, idle_chips=199), "复查趋势")]:
        publish(tmp_path/"coordinator-brief.json", sample)
        now.summary(tmp_path)
        lines = capsys.readouterr().out.splitlines()
        assert len(lines) == 3 and action in lines[0]
        if sample == status:
            assert "5.7%" in lines[1] and "获准2 未成0" in lines[2]


def test_old_owner_and_generation_change(tmp_path, monkeypatch, capsys):
    state = tmp_path / "log"
    attempts = tmp_path / "checkpoints"
    view = state / "view"
    publish(view/"batch.json", {"shards": 1})
    keys = ["prior", "new", "switched", "disappeared"]
    publish(view/"s0/active.json", keys)
    for k in keys:
        publish(view/"tasks"/(now.digest(k)+".json"), dict(task=k, owner=k, generation=2, state="running"))
        path = attempts/now.digest(k)/"2"
        publish(path/"site-program.json", dict(revision=9 if k=="new" else 8))
        publish(path/"progress-r0.json", dict(step=3))
    def second_read(_):
        publish(attempts/now.digest("new")/"2/progress-r0.json", dict(step=6))
        publish(view/"tasks"/(now.digest("switched")+".json"), dict(task="switched", owner="new", generation=3, state="running"))
        (view/"tasks"/(now.digest("disappeared")+".json")).unlink()
    monkeypatch.setattr(now.time, "sleep", second_read)
    now.watch(state, attempts, {"revision": 9}, 1)
    out = capsys.readouterr().out
    assert "增长1 不变1 换代或已结束1 缺证1" in out
    assert "旧训练版1" in out and "r8 prior g2 未见近期会话 步3→3" in out
