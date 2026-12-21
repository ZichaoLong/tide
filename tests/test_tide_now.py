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


def test_empty_registered_fleet_and_missing_ledger(tmp_path, capsys):
    report = tmp_path / "coordinator-brief.json"
    publish(report, dict(total=536, counts=dict(pending=536)))
    assert now.audit(tmp_path, tmp_path / "attempts", 60) == {}
    assert "尚无开工或让位记录" in capsys.readouterr().out
    (tmp_path / "transitions").mkdir()
    publish(report, dict(total=536, counts=dict(pending=535, accepted=1)))
    assert now.audit(tmp_path, tmp_path / "attempts", 60) is None
    assert "核对不到账本" in capsys.readouterr().out


def test_root_prefers_own_site_to_other_batch(tmp_path, monkeypatch):
    for name in ("tide", "r5"):
        publish(tmp_path / name / "locations.json", {})
        (tmp_path / name / "job.py").touch()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(now, "__file__", str(tmp_path / "r5" / "tide-now.py"))
    assert now.root_here() == tmp_path / "r5"


def test_audit_tracks_same_generation_and_crossing_window(tmp_path, capsys):
    attempts = tmp_path / "attempts"
    def event(task, rev, state, at, **extra):
        publish(tmp_path/"transitions"/(now.digest(task)+"."+str(rev)),
                dict(dict(task=task, state=state, generation=1, revision=rev,
                          at=at, owner="host"), **extra))
    event("old", 1, "running", 1)
    event("new", 1, "handover", 2, victims={"old": 1})
    event("old", 2, "pending", 13, reason="cooperative_yield")
    ack = attempts/now.digest("old")/"1/yield-ack.json"
    vote = dict(task="new", generation=1, owner="host", borrower_generation=1)
    publish(ack, dict(request=dict(vote, generation=2)))
    assert now.audit(tmp_path, attempts, 1, now=400)["unknown"] == 1
    publish(ack, dict(request=vote))
    assert now.audit(tmp_path, attempts, 1, now=400)["late"] == 1
    event("new", 2, "pending", 410, reason="handover_timeout")
    event("new", 3, "running", 412, generation=2)
    assert now.audit(tmp_path, attempts, 1, now=425)["miss"] == 1
    assert "后代已获准" in capsys.readouterr().out
    assert not now.audit(tmp_path, attempts, 1, now=800)


def test_audit_separates_permit_and_step(tmp_path):
    def event(task, rev, state, **extra):
        publish(tmp_path/"transitions"/(now.digest(task)+"."+str(rev)),
                dict(task=task, state=state, generation=1, revision=rev,
                     at=rev, owner="host", **extra))
    event("old", 1, "running")
    event("new", 1, "handover", victims={"old": 1})
    event("old", 2, "accepted")
    event("new", 2, "claimed")
    event("new", 3, "running")
    attempts = tmp_path/"attempts"
    assert now.audit(tmp_path, attempts, 15, now=700)["no_step"] == 1
    assert now.audit(tmp_path, attempts, 1, now=700)["no_step"] == 1
    publish(attempts/now.digest("new")/"1/progress-r0.json", dict(step=1))
    assert now.audit(tmp_path, attempts, 15, now=700)["step"] == 1
    assert not now.audit(tmp_path, attempts, 1, now=700)


def test_audit_multi_task_release_and_exclusions(tmp_path):
    def event(task, rev, state, at, **extra):
        publish(tmp_path/"transitions"/(now.digest(task)+"."+str(rev)),
                dict(task=task, state=state, generation=1, revision=rev,
                     at=at, owner="host", **extra))
    attempts = tmp_path/"attempts"
    for task in ("a", "b"):
        event(task, 1, "running", 1)
    event("new", 1, "handover", 2, victims={"a": 1, "b": 1})
    publish(attempts/now.digest("a")/"1/yield-ack.json",
            dict(request=dict(task="new", generation=1, owner="host", borrower_generation=1)))
    event("a", 2, "pending", 15, reason="cooperative_yield")
    assert now.audit(tmp_path, attempts, 1, now=400)["partial"] == 1
    event("b", 2, "accepted", 401)
    assert now.audit(tmp_path, attempts, 1, now=430)["waiting"] == 1
    event("new", 2, "pending", 440, reason="lost_participant")
    assert now.audit(tmp_path, attempts, 1, now=450) == {"lost": 1}
    event("new", 2, "withdrawn", 440, reason="operator_withdrawal")
    assert now.audit(tmp_path, attempts, 1, now=450) == {"control": 1}
