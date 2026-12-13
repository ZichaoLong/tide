from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shlex
import subprocess
import sys
import threading
import time

import pytest

from scripts import bench_efs


def cli(*args):
    return subprocess.run([sys.executable, "-I", bench_efs.__file__, *args],
                          capture_output=True, text=True)


def test_prepared_samples_survive_success_and_failure(tmp_path):
    mount = tmp_path / "mount"
    mount.mkdir()
    existing = mount / "ledger.json"
    existing.write_text("existing")
    prepared = cli(mount, "--prepare-only", "--jobs", "8", "--threads", "1,4")
    assert prepared.returncode == 0, prepared.stderr
    fixture, = mount.glob("tide-efs-samples-*")
    before = {p: p.read_bytes() for p in fixture.rglob("*.json")}

    report_file = tmp_path / "report.json"
    result = cli("--prepared", fixture, "--json", report_file)
    assert result.returncode == 0, result.stderr
    assert [s.split()[0] for s in result.stdout.splitlines()[-2:]] == ["EFS-READ", "EFS-OP"]
    report = json.loads(report_file.read_bytes())
    assert report["source"] == "prepared"
    assert [p["threads"] for p in report["polls"]] == [1, 4]
    assert {p: p.read_bytes() for p in fixture.rglob("*.json")} == before

    broken = fixture / "read-4" / "2.json"
    broken.write_bytes(b"{")
    failed = cli("--prepared", fixture)
    assert failed.returncode != 0 and failed.stderr.startswith("EFS-ERROR ")
    assert str(broken.resolve()) in failed.stderr
    assert broken.read_bytes() == b"{"
    assert existing.read_text() == "existing"
    assert set(mount.iterdir()) == {existing, fixture}


def test_mount_counters_prefer_longest_component_match(monkeypatch):
    mountstats = r"""device root mounted on / with fstype nfs4
        READ: 500 510 0
device server:/data mounted on /site\040one with fstype nfs
        READ: 23 24 0
        GETATTR: 104 104 0
device local mounted on /site\040one/local with fstype ext4
device server:/other mounted on /other with fstype nfs
        READ: 990 990 0"""
    monkeypatch.setattr(Path, "read_text", lambda *args, **kwargs: mountstats)
    assert bench_efs.mount_sample(Path("/site one/samples")) == ("nfs", {"GETATTR": 104, "READ": 23})
    assert bench_efs.mount_sample(Path("/site one/local/samples")) == ("ext4", {})
    assert bench_efs.mount_sample(Path("/site one2")) == ("nfs4", {"READ": 500})


def test_trace_shape_membership_and_repeatability():
    def population(trace, at):
        return sum(row["birth"] <= at and (row["end"] is None or at < row["end"])
                   for row in trace["sessions"])

    ramp = bench_efs.field_trace("ramp", 200, 60)
    assert ramp == bench_efs.field_trace("ramp", 200, 60)
    assert [population(ramp, t) for t in (0, 15, 25, 38, 55)] == [32, 64, 200, 32, 64]
    drop = bench_efs.field_trace("drop", 200, 60)
    assert [population(drop, t) for t in (0, 45, 105)] == [200, 150, 200]
    churn = bench_efs.field_trace("turnover-25", 200, 60)
    assert len(churn["sessions"]) == 250
    assert all(population(churn, t) == 200 for t in range(120))
    for kind, tasks in (("wide", 200), ("singles", 1600)):
        rows = bench_efs.field_trace(kind, 200, 60)["sessions"]
        assert sum(r["tasks"] for r in rows) == tasks
        assert sum(r["tasks"] * r["ranks"] for r in rows) == 1600
    sparse = bench_efs.field_trace("sparse", 64, 60)
    assert sum(r["offer"] is not None for r in sparse["sessions"]) == 6


def test_candidate_selection_uses_completion_and_both_end_to_end_tails():
    def result(missing, grant, start):
        counts = dict(censored_required_tasks=missing, needed=200)
        latency = dict(report_to_visible_grant=bench_efs.distribution(grant),
                       report_to_visible_start=bench_efs.distribution(start))
        return dict(metrics=dict(counts=counts, latency=latency))

    reference = result(0, [10, 10], [10, 10])
    incomplete = result(1, [.1, .2], [.1, .2])
    assert bench_efs.baseline_score(reference) < bench_efs.baseline_score(incomplete)
    assert not bench_efs.try_32({8: reference, 16: result(0, [5, 5], [20, 20])})
    assert bench_efs.try_32({8: reference, 16: result(0, [7, 7], [7, 7])})
    assert bench_efs.try_32({8: incomplete, 16: reference})


@pytest.mark.parametrize("order", ["scan", "stream"])
def test_slow_read_bounds_concurrency_and_only_delays_scan(tmp_path, monkeypatch, order):
    trace = bench_efs.field_trace("baseline", 6, 1)
    volume = bench_efs.FieldVolume(tmp_path, create=True)
    for r in trace["sessions"]:
        volume.put("reports", r["sid"], dict(sid=r["sid"], slot=r["slot"], gen=1, seq=1, free=True, stopped=False))
    blocked, release, other_read, grant = [threading.Event() for _ in range(4)]
    mutex = threading.Lock()
    reads = dict(active=0, peak=0)
    get, put = volume.get, volume.put
    slow = trace["sessions"][0]["sid"]

    def delayed(box, key):
        with mutex:
            reads["active"] += 1
            reads["peak"] = max(reads["active"], reads["peak"])
        try:
            if key == slow:
                blocked.set()
                assert release.wait(5)
            else:
                assert blocked.wait(5)
                other_read.set()
            return get(box, key)
        finally:
            with mutex:
                reads["active"] -= 1

    def publish(box, key, *args):
        put(box, key, *args)
        if box == "grants" and key != slow:
            grant.set()

    monkeypatch.setattr(volume, "get", delayed)
    monkeypatch.setattr(volume, "put", publish)
    origin = time.monotonic()
    authority = bench_efs.FieldAuthority(volume, trace, origin, origin + 10)
    with ThreadPoolExecutor(max_workers=1) as pool:
        progress = pool.submit(authority.run, 2, order, lambda: True, lambda _: None)
        try:
            assert other_read.wait(5)
            if order == "stream":
                assert grant.wait(5)
            else:
                assert not grant.is_set()
        finally:
            release.set()
        result = progress.result(timeout=5)
    assert reads == dict(active=0, peak=2)
    assert all("grant" in c for c in result["sessions"].values())


def test_missing_session_is_censored_and_other_sessions_progress(tmp_path, monkeypatch):
    trace = bench_efs.field_trace("burst", 8, 1)
    missing = trace["sessions"][3]["sid"]
    report = bench_efs.FieldPeer.report
    monkeypatch.setattr(bench_efs.FieldPeer, "report",
                        lambda self, sid: report(self, sid) if sid != missing else None)
    r = bench_efs.local_case(tmp_path, trace, 4, "stream", .9, lambda _: None)
    m = r["metrics"]
    assert r["outcome"] == "incomplete" and r["budget_reached"]
    assert m["counts"]["completed"] == 7
    for key in ("sessions_unseen", "required_sessions_unseen", "planned_without_post", "censored_required_tasks"):
        assert m["counts"][key] == 1
    assert m["drain_after_last_offer_s"] is None
    assert m["latency"]["report_to_visible_start"]["n"] == 7
    assert m["observed_eligible_card_seconds"] > 0


def test_stream_records_observation_while_single_writer_is_blocked(tmp_path, monkeypatch):
    trace = bench_efs.field_trace("baseline", 8, 1)
    volume = bench_efs.FieldVolume(tmp_path, create=True)
    for r in trace["sessions"]:
        volume.put("reports", r["sid"], dict(sid=r["sid"], slot=r["slot"], gen=1, seq=1, free=True, stopped=False))
    writing, swept, release = [threading.Event() for _ in range(3)]
    put = volume.put

    def wait_on_claim(box, key, *args):
        if box == "claims":
            writing.set()
            assert release.wait(5)
        put(box, key, *args)

    monkeypatch.setattr(volume, "put", wait_on_claim)
    now = time.monotonic()
    server = bench_efs.FieldAuthority(volume, trace, now, now + 10)
    with ThreadPoolExecutor(max_workers=1) as pool:
        running = pool.submit(server.run, 4, "stream", lambda: True, lambda _: swept.set())
        try:
            assert writing.wait(5) and swept.wait(5)
            assert all("offer_seen" in r and "grant" not in r for r in server.log.values())
            assert sum("decision_began" in r for r in server.log.values()) == 1
        finally:
            release.set()
        running.result(timeout=5)
    assert len(volume.names("claims")) == len(volume.names("grants")) == 8


def test_departing_worker_cannot_acknowledge_a_delayed_grant(tmp_path, monkeypatch):
    trace = bench_efs.field_trace("baseline", 1, 1)
    row, = trace["sessions"]
    row.update(end=2., death="hard")
    volume = bench_efs.FieldVolume(tmp_path, create=True)
    origin = time.monotonic()
    peer = bench_efs.FieldPeer(volume, trace, origin, origin + 10)
    clock = [1.]
    monkeypatch.setattr(peer, "now", lambda: clock[0])
    peer.report(row["sid"])
    volume.put("grants", row["sid"], dict(sid=row["sid"], gen=1, tasks=1, ranks=1))
    get = volume.get

    def after_exit(box, key):
        clock[0] = 3.
        return get(box, key)

    monkeypatch.setattr(volume, "get", after_exit)
    peer.acknowledge(row["sid"])
    assert "grant_seen" not in peer.log[row["sid"]] and not volume.names("ready")


def test_fault_reads_actual_old_generation_receipts(tmp_path):
    r = bench_efs.local_case(tmp_path, bench_efs.field_trace("fault", 8, 1),
                             4, "stream", 10., lambda _: None)
    assert r["outcome"] == "complete"
    assert r["metrics"]["late_received"] == r["metrics"]["late_rejected"] == 3
    late = r["coordinator"]["late"]
    for entry in late:
        sid = entry["sid"]
        record = json.loads((tmp_path / "receipts" / (sid + "-t0.json")).read_bytes())
        assert record == dict(sid=sid, gen=1, task=0, state="completed")
        replacement = sid.replace("g001", "g002")
        assert r["producer"]["sessions"][replacement]["grant_seen"] <= entry["at"]
    assert all(p.stat().st_size == 4096 for p in (tmp_path / "reports").iterdir())
    assert r["metrics"]["groups"]["newcomers"]["grants"] == 4


def test_interrupted_case_resumes_in_a_fresh_owned_directory(tmp_path, monkeypatch):
    root = tmp_path / "mount"
    root.mkdir()
    output = tmp_path / "report.json"
    trial = bench_efs.local_case
    attempts = []

    def interrupt(path, *args):
        attempts.append(path)
        if len(attempts) == 1:
            return trial(path, *args)
        raise KeyboardInterrupt

    monkeypatch.setattr(bench_efs, "local_case", interrupt)
    with pytest.raises(KeyboardInterrupt):
        bench_efs.run_field(root, output, 1., 10.)
    a = json.loads(output.read_bytes())
    assert len(a["cases"]) == 1 and len(attempts) == 2 and attempts[1].exists()
    unrelated = root / "state"
    unrelated.mkdir()
    (unrelated / "sentinel").write_text("keep")
    (attempts[1] / "link").symlink_to(unrelated)
    with pytest.raises(KeyboardInterrupt):
        bench_efs.run_field(root, output, 1., 10.)
    b = json.loads(output.read_bytes())
    assert b["cases"] == a["cases"] and b["run"] == a["run"]
    assert b["retries"][0]["stage"] == b["current"]["stage"] == a["current"]["stage"]
    assert not attempts[1].exists() and attempts[2].is_dir() and len(set(attempts)) == 3
    assert (unrelated / "sentinel").read_text() == "keep"
    with pytest.raises(ValueError, match="不匹配"):
        bench_efs.run_field(root, output, 2., 10.)


def test_foreign_marker_and_report_writer(tmp_path):
    root = tmp_path / "mount"
    root.mkdir()
    run, attempt = "a" * 32, "b" * 32
    path = bench_efs.make_scratch(root, run, attempt)
    (path / "owner.json").write_text("{}")
    with pytest.raises(bench_efs.UnverifiedScratch):
        bench_efs.clean_scratch(root, run, attempt)
    assert (path / "owner.json").exists()
    with pytest.raises(ValueError, match="身份无效"):
        bench_efs.clean_scratch(root, "../other", attempt)
    output = tmp_path / "report.json"
    with bench_efs.report_lock(output):
        r = cli(root, "--suite", "field", "--json", output)
    assert r.returncode != 0 and "另一进程" in r.stderr
    assert not output.exists()


def test_live_handshake_and_clock_domains(tmp_path):
    root = tmp_path / "mount"
    root.mkdir()
    output = tmp_path / "report.json"
    cmd = [sys.executable, "-I", "-u", bench_efs.__file__, str(root), "--live", "--jobs", "8",
           "--window", "1", "--case-budget", "10", "--peer-wait", "8", "--json", str(output)]
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) as host:
        invitation = shlex.split(host.stdout.readline())
        assert invitation[0] == "EFS-LIVE-PEER" and invitation[-1] == "--peer"
        peer = cli(invitation[-2], "--peer")
        stdout, stderr = host.communicate(timeout=15)
    assert peer.returncode == host.returncode == 0, peer.stderr + stderr
    assert "EFS-LIVE-PEER-DONE" in peer.stdout and "start=8/8" in stdout
    result = json.loads(output.read_bytes())
    assert result["outcome"] == result["state"] == "complete"
    assert result["boot_id_comparison"] in {"same", "unknown"}
    latency = result["metrics"]["latency"]
    assert latency["reported_to_observed"]["n"] == 0  # Different clocks even in a local two-process replay.
    assert all(latency[k]["n"] == 8 for k in ("report_to_visible_grant", "grant_to_ready_observed",
                                              "ready_to_visible_start"))
    assert not list(root.iterdir())


def test_live_missing_peer_has_a_bounded_wait(tmp_path):
    root = tmp_path / "mount"
    root.mkdir()
    output = tmp_path / "report.json"
    r = cli(root, "--live", "--peer-wait", ".15", "--json", output)
    assert r.returncode and "超时" in r.stderr
    data = json.loads(output.read_bytes())
    assert data["state"] == "waiting" and "error" in data
    clean = cli(root, "--clean-live", "--json", output)
    assert clean.returncode == 0 and not list(root.iterdir())


def test_basic_cli_self(tmp_path):
    r = cli(tmp_path, "--jobs", "4", "--threads", "1,4")
    assert r.returncode == 0, r.stderr
    assert [s.split()[0] for s in r.stdout.splitlines()[-2:]] == ["EFS-READ", "EFS-OP"]
    assert not list(tmp_path.iterdir())
