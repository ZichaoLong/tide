import json
from pathlib import Path
import subprocess
import sys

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
