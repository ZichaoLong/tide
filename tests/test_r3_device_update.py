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


def test_runq_manifest_must_match_archive_commit(tmp_path):
    commit = "1" * 40
    archive = tmp_path / f"runq-{commit}.tar.gz"
    with tarfile.open(archive, "w:gz", pax_headers={"comment": "2" * 40}) as tar:
        member = tarfile.TarInfo("runq")
        member.type = tarfile.DIRTYPE
        tar.addfile(member)
    manifest = tmp_path / "release.json"
    put(manifest, dict(commit=commit, file=archive.name, bytes=archive.stat().st_size, sha256=sha(archive)))
    with pytest.raises(ValueError, match="archive commit"):
        update.packaged_runq(manifest)


def test_910b_image_requires_installed_dynamic_kernel_and_binary(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "pilotlab"))
    from r3_efs.operators import target_image
    import runtime_migration3 as migration

    marker = tmp_path / "ops.sha256"
    with pytest.raises(ValueError, match="910B"):
        target_image(tmp_path, marker)
    marker.write_text(migration.EFS_910B_INSTALLER + "\n")
    root = tmp_path / "built-in/op_impl/ai_core/tbe/kernel"
    cfg = root / "config/ascend910b/ops_legacy/gather_v2.json"
    entry = dict(opMode="dynamic", binInfo={"jsonFilePath": "ascend910b/gather_v2/GatherV2_A.json"})
    # A complete A3 index cannot satisfy a 910B installation.
    put(root / "config/ascend910_93/ops_legacy/gather_v2.json", {"binList": [entry]})
    with pytest.raises(FileNotFoundError):
        target_image(tmp_path, marker)
    put(cfg, {"binList": [entry]})
    monkeypatch.setattr(migration, "EFS_910B_GATHER", sha(cfg))
    monkeypatch.setattr(migration, "EFS_910B_KERNELS", 1)
    registry = cfg.with_name("binary_info_config.json")
    put(registry, {"GatherV2": {"binaryList": []}})
    with pytest.raises(ValueError, match="binary_info_config"):
        target_image(tmp_path, marker)
    put(registry, {"GatherV2": {"binaryList": [dict(binPath="ascend910b/gather_v2/GatherV2_A.o")]}})
    payload = root / "ascend910b/ops_legacy/gather_v2/GatherV2_A.o"
    put(payload.with_suffix(".json"), dict(binFileName="GatherV2_A", binFileSuffix=".o",
                                          sha256=hashlib.sha256(b"kernel").hexdigest()))
    with pytest.raises(FileNotFoundError):
        target_image(tmp_path, marker)
    payload.write_bytes(b"kernel")
    rec = dict(kind="efs", name="job", host="host", site="target", release="a"*64, **target_image(tmp_path, marker))
    assert migration.valid_allocation(rec, "job")["cann_ops"]["verified_binaries"] == 1
    with pytest.raises(ValueError, match="image"):
        migration.valid_allocation({**rec, "image_digest": migration.IMAGE_DIGEST}, "job")
    with pytest.raises(ValueError, match="evidence"):
        migration.valid_allocation({**rec, "cann_ops": {}}, "job")
    payload.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="SHA-256"):
        target_image(tmp_path, marker)


def test_target_refuses_wrong_image_before_any_task_claim(tmp_path, monkeypatch):
    from types import SimpleNamespace
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "pilotlab"))
    from r3_efs import node, operators
    from r3_efs.ledger import Ledger

    marker = tmp_path / "missing"
    check = operators.target_image
    monkeypatch.setattr(operators, "target_image", lambda: check(tmp_path, marker))
    monkeypatch.setattr(node, "observed_runtime", lambda: node.migration.TARGET)
    study = SimpleNamespace(ledger=Ledger(tmp_path / "state", "test"), release=tmp_path, results=tmp_path / "results")
    with pytest.raises(ValueError, match="910B"):
        node.serve(SimpleNamespace(role="target-npu"), study, tmp_path, tmp_path, {}, None,
                   runtime_receipt={"target_910b_ops": True})
    assert not (study.ledger.state / "tasks").exists() and not study.results.exists()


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
    direct = field / "update-06.tar.gz"
    assert update.direct_package(release, archive, direct) == update.direct_package(release, archive, direct)
    with tarfile.open(direct) as delivery:
        names = delivery.getnames()
        assert names[-1] == "releases/r3-efs-v6/job.py"
        assert all(n.startswith("r3-job-06/") for n in names[:-1])
        assert not any(n.endswith((".pyz", "/install.py")) for n in names)
        assert delivery.extractfile("r3-job-06/base/job.py").read() == before[old_entry]
        delivery.extractall(tmp_path, filter="data")
    assert all(p.read_bytes() == value for p, value in before.items() if p != old_entry)
    assert old_entry.read_bytes() == (tmp_path / "r3-job-06/job.py").read_bytes()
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
    damaged_module = tmp_path / "r3-job-06/controller.py"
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
