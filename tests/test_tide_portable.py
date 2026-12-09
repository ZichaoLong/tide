"""Copied task/gate bytes, moved worker outputs and contradictory attempt evidence."""

from pathlib import Path
import sys

import pytest

from pilotlab.io import sha256

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from tide_portable import Frozen, module_binding, pack, write


def project_fixture(tmp):
    data, corpus = tmp / "data", tmp / "corpus"
    data.mkdir()
    corpus.mkdir()
    write(corpus / "manifest.json", {})
    write(
        data / "manifest.json",
        {
            "schema_version": "tide-pilot-data-v3",
            "source_directory": str(corpus),
            "source_manifest_sha256": sha256(corpus / "manifest.json"),
            "files": {},
            "source_files": {},
        },
    )
    src = tmp / "original" / "pilotlab" / "worker3.py"
    src.parent.mkdir(parents=True)
    src.write_text("# witness\n")
    identity = {
        "schema": "pilot-r3-source-v1",
        "data_manifest_sha256": sha256(data / "manifest.json"),
        "source_files": {str(src): sha256(src)},
    }
    auth = tmp / "authorization.json"
    write(auth, {"selection": "frozen"})
    gate = tmp / "stage-b-gate.json"
    taskfile = tmp / "task.json"
    task = {
        "id": "r",
        "source_identity": identity,
        "phase": "b",
        "stage_b_gate": str(gate),
    }
    write(taskfile, task)
    write(
        gate,
        {
            "schema": "pilot-stage-b-gate-v1",
            "status": "passed",
            "source_identity": identity,
            "allowed_task_ids": ["r"],
            "task_sha256": {"r": sha256(taskfile)},
            "report_path": str(auth),
            "report_sha256": sha256(auth),
            "manifest_path": str(auth),
            "manifest_sha256": sha256(auth),
        },
    )
    dst = tmp / "export"
    pack(dst, [taskfile], data)
    return dst, taskfile, gate, auth


def test_frozen_gate_and_scientific_inputs_relocate_without_rewriting(tmp_path):
    from pilotlab import worker3

    dst, taskfile, gate, auth = project_fixture(tmp_path)
    target = tmp_path / "unrelated-location"
    dst.rename(target)
    frozen = Frozen(target)
    task, dest = frozen.request("r", sha256(taskfile))
    assert (
        taskfile.read_bytes() == dest.read_bytes()
        and gate.read_bytes() == frozen.path(gate).read_bytes()
    )
    gate.unlink()
    taskfile.unlink()
    auth.unlink()
    with (
        module_binding(worker3, "Path", frozen.path),
        module_binding(worker3, "sha256", lambda p: sha256(frozen.path(p))),
    ):
        assert worker3.validate_gate(task, sha256(dest))["status"] == "passed"
        frozen.path(auth).write_text("{}")
        with pytest.raises(ValueError, match="hash mismatch"):
            worker3.validate_gate(task, sha256(dest))
    with pytest.raises(ValueError, match="changed input"):
        Frozen(target)
