"""A device-only field update must reuse the bound batch and verify the code it executes."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import zipfile

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import r3_window_device_update as update
from r3_efs.assets import put, read, sha
from r3_efs.dispatch import smi_driver


def test_smi_version_is_read_per_instance():
    assert smi_driver("| npu-smi 25.5.1 version 25.5.1 |") == "25.5.1"
    assert smi_driver("| npu-smi 26.0.0 Version: 26.0.0 |") == "26.0.0"
    assert smi_driver("0 910B1 ok 92.8 46 0 /0") is None


def test_field_update_is_repeatable_and_keeps_old_run(tmp_path, monkeypatch):
    release = tmp_path / "releases/r3-efs-v6"
    run = tmp_path / "runs/r3-ab-v6"
    old_module = release / update.MODULE
    old_module.parent.mkdir(parents=True)
    old_module.write_text("# old device parser\n")
    old_entry = release / "job.py"
    old_entry.write_text("print('original rank command')\n")
    placement = release / update.PLACEMENT
    placement.write_bytes(b'        lease = placements[0]["lease"] if placements else None\n')
    monkeypatch.setattr(update, "PLACEMENT_SHA", sha(placement))
    launcher = release / "tools/runq/launcher.py"
    launcher.write_text(
        "import hashlib, json, os, sys\nfrom pathlib import Path\n"
        "module = Path(__file__).parent / 'runqlib/cloud_devices.py'\n"
        "print(json.dumps([os.environ['RUNQ_EXECUTOR'], sys.argv[-1], hashlib.sha256(module.read_bytes()).hexdigest()]))\n"
    )
    deps = [release / "worker" / n for n in ("tide_calibration_plan.py", "tide_portable.py")]
    for source in deps:
        source.parent.mkdir(exist_ok=True)
        source.write_text("# fixed input\n")
    put(release / "release.json", dict(runq={"commit": "frozen"}, files={
        str(p.relative_to(release)): dict(sha256=sha(p), size=p.stat().st_size) for p in (launcher, old_module, old_entry, placement, *deps)
    }))
    expected = sha(release / "release.json")
    monkeypatch.setattr(update, "BASE", expected)
    monkeypatch.setattr(update, "PIN", {**update.PIN, "before_sha256": sha(old_module)})
    put(run / "manifest.json", {"release": expected})
    put(run / "state/example.json", {"generation": 2})
    before = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}

    field = tmp_path / "delivery"
    created = update.build_device_update(release, field)
    assert update.build_device_update(release, field) == created
    archive = Path(created["file"])
    direct = field / "update-04.tar.gz"
    assert update.direct_package(release, archive, direct) == update.direct_package(release, archive, direct)
    with tarfile.open(direct) as delivery:
        names = delivery.getnames()
        assert names[-1] == "releases/r3-efs-v6/job.py"
        assert all(n.startswith("r3-job-04/") for n in names[:-1])
        assert not any(n.endswith((".pyz", "/install.py")) for n in names)
        assert delivery.extractfile("r3-job-04/base/job.py").read() == before[old_entry]
        delivery.extractall(tmp_path, filter="data")
    assert all(p.read_bytes() == value for p, value in before.items() if p != old_entry)
    assert old_entry.read_bytes() == (tmp_path / "r3-job-04/job.py").read_bytes()
    args = [sys.executable, "-B", str(archive), "--run-dir", str(run), "--devices"]
    report = ["container", "devices", update.PIN["sha256"]]
    assert json.loads(subprocess.check_output(args)) == report
    assert json.loads(subprocess.check_output([sys.executable, str(old_entry), "--devices"])) == report
    assert subprocess.check_output([sys.executable, str(old_entry), "_rank"], text=True).strip() == "original rank command"
    modelarts_code = tmp_path / "external-code/job.py"
    modelarts_code.parent.mkdir()
    modelarts_code.write_bytes(old_entry.read_bytes())
    assert json.loads(subprocess.check_output([sys.executable, str(modelarts_code), "--run-dir", str(run), "--devices"])) == report
    manifest = run / "manifest.json"
    mode = manifest.stat().st_mode
    manifest.chmod(0)
    try:
        if not os.access(manifest, os.R_OK):
            denied = subprocess.run([sys.executable, str(old_entry), "--devices"], capture_output=True, text=True)
            assert denied.returncode and "PermissionError" in denied.stderr and str(manifest) in denied.stderr
            assert f"uid={os.geteuid()} gid={os.getegid()}" in denied.stderr
    finally:
        manifest.chmod(mode)
    damaged_module = tmp_path / "r3-job-04/controller.py"
    damaged_module.write_bytes(b"# interrupted update\n")
    failure = subprocess.run([sys.executable, str(old_entry), "--devices"], capture_output=True, text=True)
    assert failure.returncode and str(damaged_module) in failure.stderr and "CalledProcessError" not in failure.stderr
    # Subsequent checks concern the standalone return verifier and its original build inputs.
    old_entry.write_bytes(before[old_entry])
    with zipfile.ZipFile(archive) as source:
        body = {name: source.read(name) for name in source.namelist()}
    assert hashlib.sha256(body[update.MODULE]).hexdigest() == update.PIN["sha256"]
    assert read(run / "manifest.json")["release"] == expected

    damaged = field / "damaged.pyz"
    with zipfile.ZipFile(damaged, "w") as out:
        for name, value in body.items():
            out.writestr(name, b"# changed\n" if name == update.MODULE else value)
    failure = subprocess.run([*args[:2], str(damaged), *args[3:]], capture_output=True, text=True)
    assert failure.returncode and "changed device update entry" in failure.stderr
    put(run / "manifest.json", {"release": "different"})
    failure = subprocess.run(args, capture_output=True, text=True)
    assert failure.returncode and "same batch" in failure.stderr
    old_module.write_text("# locally altered\n")
    with pytest.raises(ValueError, match="changed frozen tool"):
        update.build_device_update(release, field)


@pytest.mark.parametrize(("cases", "physical"), [
    ([], None), ([("s0-g16r2", 2)], "0,1,2,3"), ([("s2-g16r2", 2)], "0,1"), ([("s2-g8r1", 1)], "0")
])
def test_local_start_uses_only_width_needed_by_phase(tmp_path, monkeypatch, cases, physical):
    import r3_local_npu_allocation as local

    calls = []
    rows = [dict(site="local-npu", case=case, world=world) for case, world in cases]
    monkeypatch.setattr(local.subprocess, "check_output", lambda *args, **kwargs: "\n".join(map(json.dumps, rows)))
    monkeypatch.setattr(local.subprocess, "run", lambda argv, **kwargs: calls.append(argv))
    local.start(tmp_path, tmp_path / "field.pyz", "test-allocation")
    if physical is None:
        assert not calls
    else:
        argv, = calls
        assert argv[argv.index("--candidate-ids") + 1] == physical
        assert int(argv[argv.index("--npu-count") + 1]) == len(physical.split(","))


def test_handoff_runs_prefix_then_acquires_selected_four_and_exports(tmp_path, monkeypatch):
    import r3_local_npu_allocation as local

    states = iter([False, False, True])
    queues = iter([[dict(name="prefix", site="local-npu", case="s2-prefix", world=1)],
                   [dict(name="formal", site="local-npu", case="s2-g64r4", world=4)]])
    calls = []
    def run(argv, **kwargs):
        assert "--init" in argv and "--role" in argv
        return subprocess.CompletedProcess(argv, 0)
    def status(argv, **kwargs):
        assert argv[-1] == "--status"
        return json.dumps(dict(final_published=next(states), claimed={}, draining=False, blocked={}))
    monkeypatch.setattr(local, "wait_for_unit", lambda name: calls.append(name))
    monkeypatch.setattr(local.subprocess, "run", run)
    monkeypatch.setattr(local.subprocess, "check_output", status)
    monkeypatch.setattr(local, "ready_queue", lambda cmd: next(queues))
    monkeypatch.setattr(local, "start", lambda *args, rows, wait: calls.append((rows[0]["world"], wait)))
    monkeypatch.setattr(local, "publish_local_final", lambda cmd, root, out: calls.append(out.name))
    local.handoff(tmp_path, tmp_path / "offline.pyz", "new", "old", tmp_path / "final.tar.gz")
    assert calls == ["old", "new", (1, True), (4, True), "final.tar.gz"]
