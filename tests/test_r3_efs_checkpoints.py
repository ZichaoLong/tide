import hashlib
import json
from pathlib import Path
import sys
import tarfile
from types import SimpleNamespace

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
from r3_efs.ledger import Ledger, bind
from tide_efs import configure
from tide_efs_checkpoints import Run, compact, compact_reports, digest, embedding_blocked, export_attempt, rank_failures, usage


@pytest.fixture
def shared(tmp_path):
    run = tmp_path / "mount/runs/study"
    manifest = dict(schema="tide-r3-efs-run/v2", release="e" * 64)
    roots = dict(state=run / "leases", results=run / "results", checkpoints=run / "weights")
    bind(run / "manifest.json", manifest)
    configure(run, roots, manifest, {}, None)
    return Run(SimpleNamespace(run_dir=run, state_dir=roots["state"], results_dir=roots["results"],
                               checkpoint_dir=roots["checkpoints"], object_dir=None))


def writer(run, status="completed", native=False):
    ledger = Ledger(run.state, "worker1")
    binding = "b" * 64
    case = "s0-g16r2"
    task = "model-b" if native else f"seg/{binding}/{case}@128"
    c = ledger.claim(task, 1)
    attempt = run.cp / "attempts" / c.token
    work = dict(kind="native", name=task) if native else dict(kind="segment", name=task, binding=binding,
                                                             case=case, world=2, limit=128)
    bind(attempt / "task.json", work)
    area = attempt / "models" / binding
    out = attempt / "output" if native else area / "out" / case
    folder = out / "checkpoints"
    folder.mkdir(parents=True)
    (run.cp / "objects").mkdir(exist_ok=True)
    groups = []
    for t in (64, 128):
        ranks = []
        for i in range(1 if native else 2):
            name = f"step-{t:09d}-ab12cdef01.pt" if native else f"g1-t{t}-r{i}.pt"
            body = (str(t) + str(i)).encode()
            path = folder / name
            path.write_bytes(body)
            h = digest(path)
            if t == 128:
                (run.cp / "objects" / h).write_bytes(body)
            ranks.append(dict(sha256=h, path="/another/mount/" + name, tokens=t, generation=1,
                              coverage="stream", parameters="common"))
        groups.append(ranks)
    prev, current = groups
    if native:
        bind(out / "checkpoint.json", dict(current=current[0], previous=prev[0]))
        product = dict(checkpoint=current[0]["sha256"], attempt=c.token)
        recovery = dict(kind="native", resume={"sha256": current[0]["sha256"]},
                        observation={"checkpoint": current[0]})
    else:
        bind(area / "plan.json", {"cases": {case: {"ranks": 2}}})
        plan = digest(area / "plan.json")
        for rows, file in ((prev, "resume-previous.json"), (current, "resume.json")):
            snapshot = dict(case=case, plan=plan, tokens=rows[0]["tokens"], ranks=rows, coverage="stream")
            bind(out / file, snapshot)
        product = dict(attempt=c.token, records={"resume.json": snapshot},
                       endpoint=dict(plan=plan, case=case, world=2, tokens=128, checkpoints=current))
        recovery = dict(kind="segment", record=snapshot)
    if status != "claimed":
        ledger.decide(c, status, product=product if status == "completed" else None,
                      recovery=None if status == "completed" else recovery, reason="test")
    return task, folder, prev, current


@pytest.mark.parametrize("native", [True, False])
def test_compact_and_relocate_successful_generation(shared, tmp_path, native):
    task, folder, prev, current = writer(shared, native=native)
    first = folder / Path(current[0]["path"]).name
    old = folder / Path(prev[0]["path"]).name
    assert compact(shared, drop_previous=True)["files"] == 2*len(current)
    assert not first.is_symlink() and old.is_file()
    compact(shared, apply=True)
    assert first.is_symlink() and not Path(first.readlink()).is_absolute() and old.is_file()
    compact(shared, apply=True, drop_previous=True)
    assert not old.exists() and digest(first) == current[0]["sha256"]
    assert compact(shared, apply=True, drop_previous=True).get("files", 0) == 0
    other = tmp_path / "moved"
    relative = first.relative_to(shared.cp)
    shared.cp.rename(other)
    assert digest(other / relative) == current[0]["sha256"]


def test_refuse_to_drop_before_last_rank_is_verified(shared):
    task, folder, prev, current = writer(shared)
    _, healthy, _, healthy_current = writer(shared, native=True)
    (shared.cp / "objects" / current[1]["sha256"]).write_bytes(b"broken")
    result = compact(shared, apply=True, drop_previous=True)
    assert result["errors"] == [dict(task=task, generation=1, reason="固定对象校验失败 " + current[1]["sha256"])]
    assert (healthy / Path(healthy_current[0]["path"]).name).is_symlink()
    for part in prev + current:
        assert not (folder / Path(part["path"]).name).is_symlink()
        assert digest(folder / Path(part["path"]).name) == part["sha256"]


@pytest.mark.parametrize("status", ["blocked", "claimed", "fenced", "retry", "released"])
def test_preserve_other_attempts_select_one_rank_and_log_tail(shared, tmp_path, status):
    task, folder, _, current = writer(shared, status)
    a = next(shared.attempts(task))
    (a.directory / "rank-0.log").write_bytes(b"z" * 300000)
    assert compact(shared, apply=True, drop_previous=True).get("files", 0) == 0
    assert usage(shared)["storage"]["attempt_tensors"]["files"] == 4
    plan = export_attempt(shared, task, 1, "auto", None, None)
    assert plan["whole_saved_group"] and plan["checkpoint_bytes"] == 8
    archive = tmp_path / "rank.tar"
    report = export_attempt(shared, task, 1, "auto", [1], archive)
    assert not report["whole_saved_group"] and report["world"] == 2
    assert archive.with_suffix(".tar.sha256").read_text() == digest(archive) + "  rank.tar\n"
    with tarfile.open(archive) as t:
        weights = [n for n in t.getnames() if n.startswith("weights/")]
        assert weights == [report["weights"][0]["member"]]
        assert hashlib.sha256(t.extractfile(weights[0]).read()).hexdigest() == current[1]["sha256"]
        assert len(t.extractfile("attempt/rank-0.log.tail").read()) == 256 * 1024
        assert json.load(t.extractfile("diagnostic.json"))["generation"] == 1
    assert (folder / "g1-t64-r0.pt").exists()
    with pytest.raises(ValueError, match="输出已存在"):
        export_attempt(shared, task, 1, "previous", None, archive)


def test_authorized_retry_preserves_prior_fault_for_export(shared, tmp_path):
    task, folder, _, _ = writer(shared, "blocked")
    ledger = Ledger(shared.state, "replacement")
    ledger.retry_blocked(task, 1)
    claim, prior = ledger.acquire(task, lambda _: None)
    assert ledger.decide(claim, "released", recovery=prior["recovery"])
    assert [a.status for a in shared.attempts(task)] == ["blocked", "released"]
    assert not compact(shared, apply=True, drop_previous=True)["errors"]
    assert (folder / "g1-t64-r0.pt").is_file()
    receipt = {"state": "failed", "reason": "rank 1 exited 1", "rc": 1}
    bind(next(shared.attempts(task)).directory / "runq-receipt.json", receipt)
    logs = tmp_path / "logs.tar"
    export_attempt(shared, task, 1, "none", None, logs)
    with tarfile.open(logs) as archive:
        assert json.load(archive.extractfile("state/retry.json"))["generation"] == 1
        assert json.load(archive.extractfile("attempt/runq-receipt.json")) == receipt
        assert not any(n.startswith("weights/") for n in archive.getnames())


def test_rank_failures_counts_attempts_and_reports_underlying_evidence(shared):
    task, _, _, _ = writer(shared, "claimed")
    ledger = Ledger(shared.state, "worker1")
    reason = "runq rank state ['failed']"
    first = ledger.claim(task, 1)
    assert ledger.decide(first, "retry", reason=reason)
    second, _ = ledger.acquire(task, lambda _: None)
    previous = next(shared.attempts(task))
    folder = shared.cp / "attempts" / second.token
    work = previous.work()
    bind(folder / "task.json", work)
    bind(folder / "runq-receipt.json", {"state": "failed", "reason": "rank 1 exited 1", "rc": 1})
    trace_dir = folder / "models" / work["binding"] / "out" / work["case"]
    bind(trace_dir / "failure-g2-r1.json", {"trace": "ImportError: missing library\nRuntimeError: backend failed"})
    bind(trace_dir / "failure-g1-r0.json", {"trace": "from another generation"})
    (folder / "rank-0.log").write_bytes(b"p" * 8000 + b"peer stopped")
    assert ledger.decide(second, "blocked", reason=reason)
    other = Ledger(shared.state, "worker2")
    claim = other.claim("early", 1)
    bind(shared.cp / "attempts" / claim.token / "runq-receipt.json", {"state": "failed", "reason": "worker outside allocation"})
    assert other.decide(claim, "retry", reason=reason)
    resumed, _ = other.acquire("early", lambda _: None)
    assert other.decide(resumed, "completed")
    assert other.decide(other.claim("unrelated", 1), "blocked", reason="missing parent")
    report = rank_failures(shared)
    assert (report["failed_attempts"], report["distinct_tasks"]) == (3, 2)
    assert report["failed_attempts_by_session"] == {"worker1": 2, "worker2": 1}
    assert report["last_decision_by_task"] == {"blocked": 1, "completed": 1}
    rows = {r["task"]: r for r in report["recent_examples"]}
    assert rows["early"]["ranks"] == [] and rows["early"]["runq"]["reason"] == "worker outside allocation"
    row = rows[task]
    assert row["generation"] == 2 and row["runq"]["rc"] == 1
    assert len(row["ranks"][0]["log_tail"]) == 4096 and "peer stopped" in row["ranks"][0]["log_tail"]
    assert "trace" not in row["ranks"][0] and "ImportError: missing library" in row["ranks"][1]["trace"]
    signature = "561103: json configuration file of operator [aclnnEmbedding_1_GatherV2AiCore] cannot be found"
    (folder / "rank-0.log").write_text(signature)
    assert embedding_blocked(shared)["matched"] == []  # Only rank 1 exited with this error.
    (folder / "rank-1.log").write_text(signature)
    assert embedding_blocked(shared) == dict(
        matched=[dict(task=task, generation=2, rank=1, attempt_dir=str(folder))], other_blocked=1, ledger_read_errors=[])
    ledger.retry_blocked(task, 2)
    assert embedding_blocked(shared)["matched"] == []


def test_corrupt_or_unsaved_fault_can_be_collected_separately(shared, tmp_path):
    task, folder, _, current = writer(shared, "blocked")
    suspect = folder / "g1-t128-r0.pt"
    suspect.write_bytes(b"truncated")
    (shared.cp / "objects" / current[0]["sha256"]).unlink()
    with pytest.raises(ValueError, match="正文摘要不符"):
        export_attempt(shared, task, 1, "auto", None, tmp_path / "invalid.tar")
    assert not (tmp_path / "invalid.tar").exists()
    report = export_attempt(shared, task, 1, "none", None, tmp_path / "evidence.tar", suspect.name)
    assert report["weights"] == [] and report["suspect"]["observed_sha256"] == digest(suspect)
    assert export_attempt(shared, task, 1, "previous", None, None)["tokens"] == 64
    ledger = Ledger(shared.state, "no-first-save")
    claim = ledger.claim("early", 1)
    ledger.decide(claim, "blocked", reason="startup")
    assert export_attempt(shared, "early", 1, "auto", None, None)["source"] == "no_saved_point"
    with pytest.raises(ValueError, match="无效名称"):
        export_attempt(shared, task, 1, "none", None, None, "../elsewhere.pt")


def test_parent_and_relocated_held_group(shared):
    task, _, _, current = writer(shared)
    seg = next(shared.attempts(task))
    binding = seg.work()["binding"]
    case = seg.work()["case"]
    c = Ledger(shared.state, "confirm").claim("held/model", 1)
    a = shared.cp / "attempts" / c.token
    bind(a / "task.json", dict(kind="held", name=c.task, case=case, model="model", binding=binding, world=1))
    area = a / "models" / binding
    plan = area / "plan.json"
    bind(plan, dict(cases={case: dict(ranks=2, start=64, prefix_case="p0")}))
    prefix = dict(tokens=64, sha256=current[0]["sha256"])
    bind(area / "out/p0/prefix.json", dict(checkpoint=prefix, tokens=64, plan=digest(plan)))
    bind(area / "out" / case / "resume.json",
         dict(case=case, plan=digest(plan), tokens=128, ranks=current, coverage="stream"))
    assert export_attempt(shared, c.task, 1, "parent", None, None)["weights"][0]["sha256"] == prefix["sha256"]
    assert export_attempt(shared, c.task, 1, "current", None, None)["world"] == 2


def test_export_requires_owner_when_two_ledgers_have_same_generation(shared):
    task, _, _, _ = writer(shared, "blocked")
    other = Ledger(shared.state / "k1-005", "worker2")
    claim = other.claim(task, 1)
    other.decide(claim, "blocked", reason="independent site cohort")
    with pytest.raises(ValueError, match="--owner.*worker1.*worker2"):
        export_attempt(shared, task, 1, "none", None, None)
    assert export_attempt(shared, task, 1, "none", None, None, owner="worker2")["owner"] == "worker2"


def test_log_only_when_work_record_is_damaged(shared, tmp_path):
    task, _, _, _ = writer(shared, "blocked")
    attempt = next(shared.attempts(task))
    (attempt.directory / "task.json").write_bytes(b"partial")
    (attempt.directory / "rank-1.log").write_bytes(b"worker failed")
    output = tmp_path / "log-only.tar"
    report = export_attempt(shared, task, 1, "none", None, output)
    assert report["task_metadata_error"] and report["weights"] == []
    with tarfile.open(output) as archive:
        assert archive.extractfile("attempt/rank-1.log.tail").read() == b"worker failed"
        assert archive.extractfile("attempt/task.json").read() == b"partial"


def test_periodic_compaction_drains_and_obeys_deadline(shared, monkeypatch):
    from tide_efs_checkpoints import time
    owner = Ledger(shared.state, "worker1")
    claim = owner.claim("ongoing", 1)
    bind(shared.results / "final.json", {})
    (shared.root / "manifest.json").write_text(json.dumps({**shared.manifest, "deadline": 100}))
    args = SimpleNamespace(run_dir=shared.root, state_dir=shared.state, checkpoint_dir=shared.cp,
                           results_dir=shared.results, object_dir=None, every=30, apply=True, drop_previous=True)
    sleeps = []
    def finish(seconds):
        sleeps.append(seconds)
        owner.decide(claim, "released")
    monkeypatch.setattr(time, "time", lambda: 95)
    monkeypatch.setattr(time, "sleep", finish)
    assert [r["claimed"] for r in compact_reports(args)] == [1, 0]
    assert sleeps == [5]
    (shared.results / "final.json").unlink()
    monkeypatch.setattr(time, "time", lambda: 101)
    assert len(list(compact_reports(args))) == 1
    assert sleeps == [5]

    (shared.root / "manifest.json").write_text(json.dumps({**shared.manifest, "schema":"tide-r3-efs-run/v4", "deadline":None}))
    def finish_open(seconds):
        sleeps.append(seconds)
        bind(shared.results / "final.json", {})
    monkeypatch.setattr(time, "sleep", finish_open)
    assert len(list(compact_reports(args))) == 2
    assert sleeps == [5, 30]
