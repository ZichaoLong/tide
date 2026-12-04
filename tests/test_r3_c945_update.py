import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile
import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
import r3_c945_install as installer
from r3_c945_job import PROGRAM, RELEASE, RUN
from r3_c945_package import installer_bytes
from r3_efs.ledger import Ledger
from r3_window_split import runtime_bundle


def sha(body):
    return hashlib.sha256(body).hexdigest()


def baseline(root):
    rel = root / RELEASE
    rel.mkdir(parents=True)
    (root / RUN).mkdir(parents=True)
    (rel / "job.py").write_text("# original c945 science entry\n")
    meta = dict(schema="tide-r3-efs/v6", production="test", files={
        "job.py": {"sha256": sha((rel / "job.py").read_bytes())}})
    (rel / "release.json").write_text(json.dumps(meta))
    release = sha((rel / "release.json").read_bytes())
    (root / RUN / "manifest.json").write_text(json.dumps(
        dict(schema="tide-r3-efs-run/v6", production="test", release=release, deadline=None)))
    return release


CONTROLLER = b'''import json, os, subprocess, sys, time
def main(*, release, programs, runtime_receipt):
    rev = runtime_receipt["program_revision"]
    if sys.argv[1:2] == ["_rank"]:
        print("rank-" + rev, flush=True)
        return
    from pathlib import Path
    root = Path(json.loads((programs / "field-root.json").read_bytes())["root"])
    owner = "test-live-session"
    run = root / "runs/r3-ab-v6"
    folder = run / "results/sessions" / owner
    beat = run / "state/sessions" / (owner + ".json")
    beat.parent.mkdir(parents=True, exist_ok=True)
    folder.mkdir(parents=True, exist_ok=True)
    (folder/"allocation.json").write_text(json.dumps({"device_runtime":runtime_receipt}))
    beat.write_text(json.dumps({"at":time.time()}))
    print("ready-" + rev, flush=True)
    sys.stdin.readline()
    subprocess.run([sys.executable, "-B", str(programs / "job.py"), "_rank"], check=True)
    (folder/"status.json").write_text('{"state":"stopped"}')
'''


def package(tmp, release, revision, *, ledger_format=1, sources=None, guide=None):
    tmp.mkdir(parents=True, exist_ok=True)
    entry = (sources or {}).get("r3_c945_job.py", (SCRIPTS / "r3_c945_job.py").read_bytes())
    files = {"controller.py": CONTROLLER, "FIELD-GUIDE.md": (guide or str(revision)).encode(),
             "c945-launcher.py": entry}
    spec = dict(release=release, program_revision=revision, ledger_format=ledger_format,
                entry_sha256=sha(entry), files={k: sha(v) for k,v in files.items()}, base_runq="fixture",
                adapter={}, protocol="independent", local_npu_model="fixture", target_910b_ops=True, target_hbm=True)
    runtime = tmp / f"payload-{revision}.zip"
    with zipfile.ZipFile(runtime, "w") as archive:
        for key, value in files.items():
            archive.writestr(zipfile.ZipInfo(key), value)
        archive.writestr(zipfile.ZipInfo("runtime.json"), json.dumps(spec))
    bundle, _ = runtime_bundle(runtime)
    path = tmp / f"update-{revision:03d}.py"
    path.write_bytes(installer_bytes(bundle, sources=sources))
    return path, bundle


def command(*args, check=True):
    result = subprocess.run([sys.executable, "-B", *map(str, args)], capture_output=True, text=True, timeout=20)
    if check:
        assert result.returncode == 0, result.stderr
        return result.stdout.strip()
    assert result.returncode != 0
    return result.stderr


def test_original_skip_repeat_race_and_platform_bootstrap(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    release = baseline(a)
    baseline(b)
    one, two, three = [package(tmp_path / "dist", release, i)[0] for i in (1, 2, 3)]
    assert json.loads(command(three, "--root", a))["revision"] == "003"
    assert json.loads(command(one, "--root", b))["status"] == "installed"
    original = (b / RELEASE / "job.py").read_bytes()
    run = b / RUN
    saved = run / "checkpoints/attempts/checkpoint.pt"
    saved.parent.mkdir(parents=True)
    saved.write_bytes(b"checkpoint")
    old = run / "results/accepted.json"
    old.parent.mkdir()
    old.write_bytes(b'{"accepted":true}')
    with subprocess.Popen([sys.executable, str(two), "--root", str(b)], stdout=subprocess.PIPE) as peer:
        command(three, "--root", b)
        peer.communicate(timeout=10)
        assert peer.returncode == 0
    assert json.loads(command(three, "--root", b))["status"] == "already_installed"
    assert json.loads(command(one, "--root", b))["status"] == "newer_installed"
    assert json.loads(command(b / "job.py", "--version"))["revision"] == "003"
    assert (b / RELEASE / "job.py").read_bytes() == original
    assert saved.read_bytes() == b"checkpoint" and old.read_bytes() == b'{"accepted":true}'
    uploaded = tmp_path / "platform/job.py"
    uploaded.parent.mkdir()
    shutil.copyfile(b / "job.py", uploaded)
    assert command(uploaded, "--run-dir", run, "--guide") == "3"
    assert json.loads(command(uploaded, "--run-dir", run, "--version"))["root"] == str(b)
    assert command(three, "--guide") == "3"


def test_interrupted_public_entry_can_be_repaired_without_downgrade(tmp_path, monkeypatch):
    root = tmp_path / "efs"
    release = baseline(root)
    one, _ = package(tmp_path, release, 1)
    command(one, "--root", root)
    original = (root / "job.py").read_bytes()
    entry = original + b"\n# compatible launcher revision\n"
    three, body = package(tmp_path, release, 3, sources={"r3_c945_job.py": entry})
    replace = os.replace

    def interrupt(src, dst):
        if dst == root / "job.py":
            raise OSError("test interrupted launcher publication")
        replace(src, dst)

    with monkeypatch.context() as patch:
        patch.setattr(installer.os, "replace", interrupt)
        with pytest.raises(OSError, match="interrupted launcher"):
            installer.install(root, body, entry, three.name)
    assert (root / "job.py").read_bytes() == original
    assert json.loads(command(root / "job.py", "--version"))["revision"] == "003"
    assert json.loads(command(one, "--root", root))["status"] == "newer_installed"
    assert (root / "job.py").read_bytes() == entry


def test_status_reads_individual_session_versions_from_allocation(tmp_path):
    from r3_efs.ledger import bind
    from test_r3_efs_exchange import NPU_SITE, fixture_release, setup_site
    src, owners, manifest = fixture_release(tmp_path, version="v6")
    study = setup_site(tmp_path / "site", src, owners, manifest, NPU_SITE)
    for owner, runtime in (("original", {}), ("active-one", {"program_revision": "001"}),
                           ("active-three", {"program_revision": "003"})):
        bind(study.results / "sessions" / owner / "allocation.json", dict(name=owner, device_runtime=runtime))
    sessions = study.status()["sessions"]
    assert {owner: row["program_revision"] for owner, row in sessions.items()} == {
        "original": None, "active-one": "001", "active-three": "003"}


def test_private_rank_log_keeps_traceback_after_the_worker_replaces_argv(tmp_path):
    root = tmp_path / "snapshot"
    root.mkdir()
    (root / "field-root.json").write_text(json.dumps(dict(root=str(tmp_path), base=str(tmp_path / RELEASE))))
    spec = dict(files={}, release="c945", base_runq="runq", adapter={}, protocol="independent",
                local_npu_model="model", target_910b_ops=True, target_hbm=True)
    index = json.dumps(spec).encode()
    (root / "runtime.json").write_bytes(index)
    (root / "job.py").write_bytes((SCRIPTS / "r3_window_plain_job.py").read_bytes().replace(
        b"@RUNTIME_INDEX_SHA256@", sha(index).encode()))
    (root / "controller.py").write_text(
        "import sys\ndef main(**kwargs):\n"
        "    sys.argv[1:] = ['model-area', 'training-plan']\n"
        "    raise RuntimeError('rank failed after worker argument parsing')\n")
    log = command(root / "job.py", "_rank", check=False)
    assert "Traceback (most recent call last):" in log
    assert log.rstrip().endswith("RuntimeError: rank failed after worker argument parsing")


def test_reject_damaged_package_wrong_root_manifest_and_revision_conflict(tmp_path):
    root = tmp_path / "site"
    release = baseline(root)
    one, _ = package(tmp_path / "first", release, 1)
    bad = tmp_path / "bad.py"
    bad.write_bytes(one.read_bytes() + b"\n# truncated transport replacement\n")
    assert "SHA-256" in command(bad, "--root", root, check=False)
    manifest = root / RUN / "manifest.json"
    valid = manifest.read_bytes()
    manifest.write_text("{}")
    assert "运行清单" in command(one, "--root", root, check=False)
    manifest.write_bytes(valid)
    other = tmp_path / "other"
    baseline(other)
    (other / RELEASE / "release.json").write_text('{"batch":"other"}')
    assert "c945" in command(one, "--root", other, check=False)
    assert not (root / PROGRAM).exists() and not (other / PROGRAM).exists()
    (root / "job.py").write_bytes(b"# user launcher")
    assert "已保留" in command(one, "--root", root, check=False)
    assert (root / "job.py").read_bytes() == b"# user launcher" and not (root / PROGRAM / "current.bundle").exists()
    (root / "job.py").unlink()
    command(one, "--root", root)
    conflict, _ = package(tmp_path / "other-release", release, 1, guide="other bytes")
    assert "绑定其他内容" in command(conflict, "--root", root, check=False)
    assert command(root / "job.py", "--guide") == "1"


def test_original_ledger_acceptance_and_checkpoint_resume_after_direct_upgrade(tmp_path):
    root = tmp_path / "efs"
    release = baseline(root)
    run = root / RUN
    before = Ledger(run / "state", "old")
    finished = before.claim("completed-task", 1)
    assert before.decide(finished, "completed", product={"tokens": 1024})
    paused = before.claim("partial-task", 1)
    checkpoint = run / "checkpoints" / paused.token / "rank-0.pt"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(b"fixture checkpoint bytes")
    recovery = dict(path=str(checkpoint.relative_to(run)), sha256=sha(checkpoint.read_bytes()), tokens=512)
    assert before.decide(paused, "released", recovery=recovery)
    three, _ = package(tmp_path, release, 3)
    command(three, "--root", root)
    after = Ledger(run / "state", "new")
    assert after.inspect("completed-task")[1]["product"] == {"tokens": 1024}
    claim, prior = after.acquire("partial-task", lambda _: None)
    assert claim.generation == 2 and prior["recovery"] == recovery
    assert sha((run / prior["recovery"]["path"]).read_bytes()) == recovery["sha256"]


def pause_at_replace(root, body, ready, proceed):
    real_replace = os.replace
    def replace(src, dest):
        if dest.name == "current.bundle":
            ready.set()
            proceed.wait(20)
        return real_replace(src, dest)
    installer.os.replace = replace
    installer.install(root, body, (SCRIPTS / "r3_c945_job.py").read_bytes(), "fixture")


def test_killed_installer_keeps_previous_revision_and_rank_pinned(tmp_path):
    root = tmp_path / "site"
    release = baseline(root)
    one, _ = package(tmp_path, release, 1)
    three, body = package(tmp_path, release, 3)
    command(one, "--root", root)
    entry = root / "job.py"
    with subprocess.Popen([sys.executable, "-B", str(entry)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          text=True) as old:
        assert old.stdout.readline().strip() == "ready-001"
        ctx = multiprocessing.get_context("fork")
        ready, proceed = ctx.Event(), ctx.Event()
        proc = ctx.Process(target=pause_at_replace, args=(root, body, ready, proceed))
        proc.start()
        try:
            assert ready.wait(10)
        finally:
            proc.kill()
            proc.join(10)
        assert proc.exitcode < 0 and command(entry, "--guide") == "1"
        command(three, "--root", root)
        assert command(entry, "--guide") == "3"
        assert old.communicate("\n", timeout=10)[0].strip() == "rank-001" and old.returncode == 0
    assert not list((root / PROGRAM).glob(".next-*"))


def test_schema_migration_names_writer_resumes_and_preserves_receipts(tmp_path):
    root = tmp_path / "site"
    release = baseline(root)
    one, _ = package(tmp_path, release, 1)
    source = (SCRIPTS / "r3_c945_install.py").read_text()
    steps = '''def to_two(root):
    (root / RUN / "step2.json").write_text("2")
def to_three(root):
    if (root / "interrupt").exists():
        raise ValueError("migration interrupted")
    (root / RUN / "step3.json").write_text("3")
MIGRATIONS = {2: to_two, 3: to_three}'''
    three, _ = package(tmp_path, release, 3, ledger_format=3,
                       sources={"r3_c945_install.py": source.replace("MIGRATIONS = {}", steps).encode()})
    command(one, "--root", root)
    with subprocess.Popen([sys.executable, str(root / "job.py")], stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE, text=True) as old:
        assert old.stdout.readline().strip() == "ready-001"
        assert "test-live-session" in command(three, "--root", root, check=False)
        assert not (root / PROGRAM / "migration.json").exists()
        assert old.communicate("\n", timeout=10)[0].strip() == "rank-001"
    (root / "interrupt").touch()
    assert "migration interrupted" in command(three, "--root", root, check=False)
    assert json.loads((root / PROGRAM / "migration.json").read_bytes())["completed"] == 2
    assert "update-003.py" in command(root / "job.py", "--guide", check=False)
    assert "update-003.py" in command(one, "--root", root, check=False)
    (root / "interrupt").unlink()
    assert json.loads(command(three, "--root", root))["ledger_format"] == 3
    assert (root / RUN / "step3.json").read_text() == "3"
    assert (root / RUN / "results/sessions/test-live-session/allocation.json").is_file()
    assert not (root / PROGRAM / "migration.json").exists()
