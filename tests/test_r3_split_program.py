import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tarfile
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from r3_window_split import program_package


def test_frozen_base_is_independent_of_live_runs_and_installed_program(tmp_path, monkeypatch):
    import r3_window_split
    from r3_window_target import OBJECTS, RELEASE, RUN

    root = tmp_path / "source"
    release = root / RELEASE
    run = root / RUN
    run.mkdir(parents=True)
    (root / OBJECTS).mkdir(parents=True)
    release.mkdir(parents=True)
    data = b"frozen input"
    digest = hashlib.sha256(data).hexdigest()
    (root / OBJECTS / digest).write_bytes(data)
    files = {
        "job.py": b"print('frozen implementation')",
        "objects.json": json.dumps({digest: {"size": len(data)}}).encode(),
        "FIELD-GUIDE.md": b"frozen guide",
        "input-checksums.sha256": f"{digest}  {OBJECTS}/{digest}\n".encode(),
    }
    catalog = {}
    for name, body in files.items():
        (release / name).write_bytes(body)
        catalog[name] = dict(sha256=hashlib.sha256(body).hexdigest(), size=len(body))
    spec = json.dumps(dict(schema="tide-r3-efs/v6", files=catalog, production="fixture")).encode()
    (release / "release.json").write_bytes(spec)
    identity = hashlib.sha256(spec).hexdigest()
    monkeypatch.setattr(r3_window_split, "BASE", identity)
    template = json.dumps(dict(schema="tide-r3-efs-run/v6", production="fixture", release=identity, deadline=None)).encode()
    (run / "manifest.json").write_bytes(template)
    first = r3_window_split.base_package(root, tmp_path / "first.tar")
    (run / "checkpoints").mkdir()
    (run / "checkpoints/in-progress").write_bytes(b"live checkpoint")
    (root / "r3-program").mkdir()
    (root / "r3-program/runtime.bundle").write_bytes(b"new controller")
    second = r3_window_split.base_package(root, tmp_path / "second.tar")

    assert first["sha256"] == second["sha256"]
    with tarfile.open(second["archive"]) as archive:
        assert set(archive.getnames()) == {
            *(f"base/{name}" for name in files), "base/release.json", "base/run-manifest.json",
            f"{OBJECTS}/{digest}", "TARGET-INPUTS.sha256",
        }
        assert archive.extractfile("base/run-manifest.json").read() == template
        assert archive.extractfile(f"{OBJECTS}/{digest}").read() == data


def build(root, version, base):
    source = f"""import sys, subprocess
def main(*, release, programs, runtime_receipt):
    if sys.argv[1:2] == ['_rank']:
        print('{version}', flush=True)
    else:
        print('ready', flush=True)
        sys.stdin.readline()
        subprocess.check_call([sys.executable, '-B', str(programs/'job.py'), '_rank'])
"""
    files = {"controller.py": source.encode(), "FIELD-GUIDE.md": version.encode()}
    spec = dict(release=base, files={k: hashlib.sha256(v).hexdigest() for k, v in files.items()},
                base_runq="fixture", adapter={}, protocol="fixture", local_npu_model="fixture",
                target_910b_ops=True, target_hbm=True)
    original = root / (version + ".zip")
    with zipfile.ZipFile(original, "w") as data:
        for name, body in files.items():
            data.writestr(name, body)
        data.writestr("runtime.json", json.dumps(spec))
    result = root / (version + ".tar.gz")
    program_package(original, result)
    return result


def test_legacy_and_new_base_install_and_live_rank_pin(tmp_path):
    root = tmp_path / "efs"
    base = root / "base"
    base.mkdir(parents=True)
    frozen = b'{"schema":"tide-r3-efs/v6","production":"p"}'
    (base / "release.json").write_bytes(frozen)
    sha = hashlib.sha256(frozen).hexdigest()
    template = json.dumps(dict(schema="tide-r3-efs-run/v6", production="p", release=sha, deadline=None)).encode()
    (base / "run-manifest.json").write_bytes(template)
    one, two = (build(tmp_path, v, sha) for v in ("one", "two"))
    with tarfile.open(one) as archive:
        assert all(m.name.startswith("r3-program/") for m in archive)
        archive.extractall(root, filter="data")
    entry = root / "releases/r3-efs-v6/job.py"
    program = root / "r3-program/job.py"
    py = [sys.executable, "-B"]
    subprocess.run([*py, program, "--install"], check=True)
    run = root / "runs/r3-ab-v6"
    assert (run / "manifest.json").read_bytes() == template
    (run / "sentinel").write_text("live")
    uploaded = tmp_path / "platform/job.py"
    uploaded.parent.mkdir()
    uploaded.write_bytes(entry.read_bytes())
    with subprocess.Popen([*py, entry, "--hold"], text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as old:
        assert old.stdout.readline().strip() == "ready"
        subprocess.run([*py, entry, "--install", two], check=True)
        output = subprocess.check_output([*py, uploaded, "--run-dir", run, "--guide"], text=True)
        assert output.strip() == "two"
        assert old.communicate("\n", timeout=10)[0].strip() == "one"
        assert old.returncode == 0
    legacy = root / "r3-job-06/base"
    legacy.parent.mkdir()
    base.rename(legacy)
    (legacy / "run-manifest.json").unlink()
    subprocess.run([*py, entry, "--install", one], check=True)
    assert (run / "sentinel").read_text() == "live"
    assert subprocess.check_output([*py, entry, "--guide"], text=True).strip() == "one"
    broken = tmp_path / "broken.tar.gz"
    broken.write_bytes(two.read_bytes()[:64])
    assert subprocess.run([*py, entry, "--install", broken], capture_output=True).returncode
    assert subprocess.check_output([*py, entry, "--guide"], text=True).strip() == "one"
