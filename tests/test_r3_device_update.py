"""A device-only field update must reuse the bound batch and verify the code it executes."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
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
    placement = release / update.PLACEMENT
    placement.write_bytes(b'        lease = placements[0]["lease"] if placements else None\n')
    monkeypatch.setattr(update, "PLACEMENT_SHA", sha(placement))
    launcher = release / "tools/runq/launcher.py"
    launcher.write_text(
        "import hashlib, json, os, sys\nfrom pathlib import Path\n"
        "module = Path(__file__).parent / 'runqlib/cloud_devices.py'\n"
        "print(json.dumps([os.environ['RUNQ_EXECUTOR'], sys.argv[-1], hashlib.sha256(module.read_bytes()).hexdigest()]))\n"
    )
    put(release / "release.json", dict(runq={"commit": "frozen"}, files={
        str(p.relative_to(release)): dict(sha256=sha(p), size=p.stat().st_size) for p in (launcher, old_module, placement)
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
    args = [sys.executable, "-B", str(archive), "--run-dir", str(run), "--devices"]
    assert json.loads(subprocess.check_output(args)) == ["container", "devices", update.PIN["sha256"]]
    assert all(p.read_bytes() == body for p, body in before.items())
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
