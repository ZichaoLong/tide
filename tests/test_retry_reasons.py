"""Exercise the same mounted CLI against a newly packed program and a frozen 004 executor."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile


ROOT = Path(__file__).resolve().parents[1]
HELPER = ROOT / "scripts/remote_site/retry_reasons.py"
PY = sys.executable


def replay(component, tmp, native):
    root = tmp / "site with spaces"
    with zipfile.ZipFile(component) as package:
        manifest = package.read("site-release.json")
        spec = json.loads(manifest)
        program = root / "programs" / hashlib.sha256(manifest).hexdigest()
        for name in spec["files"]:
            dest = program / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(package.read("payload/" + name))
        (program / "identity.json").write_text(json.dumps({k: v for k, v in spec.items() if k != "files"}))
    (root / "current").symlink_to(program.relative_to(root))
    shutil.copyfile(program / "bootstrap.py", root / "job.py")
    helper = root / "tide-retry.py"
    shutil.copyfile(HELPER, helper)
    os.environ["RUNQ_AUTHORITY_HOME"] = str(tmp / "private-host")
    sys.path[:0] = [str(program), str(program / "runq")]
    from rank import key
    from runqlib.shared_io import atomic_json
    from runqlib.work_authority import singleton, operator_turn
    from runqlib.work_ledger import Journal

    state, attempts = tmp / "state", tmp / "checkpoints"
    state.mkdir()
    attempts.mkdir()
    (state / "attempts").symlink_to(attempts)
    atomic_json(root / "locations.json", dict(site="site", state="../state", attempts="../checkpoints"))
    sample = json.loads((ROOT / "examples/remote-site/workload.json").read_bytes())
    gate = "coordinator_start_timeout"
    gates = [f"timeout-{i:02}" for i in range(27)]
    others = ["oom", "mixed", "partial-start", "unknown", "numeric", "operator", "dependency", "active", "joins-later"]
    tasks = [dict(sample["tasks"][0], id=name) for name in [*gates, *others]]
    allocation = dict(variant="cpu", start_fence=True, parts=[dict(node="one", labels={"release_picker": "1"})])
    with singleton(state), operator_turn(state):
        j = Journal(state, dict(sample, tasks=tasks, rolling=True))

        def claim(name):
            return j.claim(j.get(name), "one", allocation)

        def block(name):
            return j.transition(claim(name), "blocked", reason="rank 0 exited 1")

        def mark(head):
            atomic_json(j.attempt(head) / "prelaunch-return.json", {"reason": gate})

        def event(head, category, *, archived=False, rank=1):
            name, g = head["task"], head["generation"]
            f = state / "errors" / key(name) / f"{g}-r{rank}.json" if archived else j.attempt(head) / f"error-r{rank}.json"
            atomic_json(f, dict(task=name, generation=g, rank=rank, category=category, fact="fixture"))

        for name in gates:
            mark(block(name))
        # A previous-generation marker must not turn a current OOM into a timeout.
        old = claim("oom")
        mark(old)
        j.transition(old, "pending")
        event(block("oom"), "OOM", archived=True)
        mixed = block("mixed")
        mark(mixed)
        event(mixed, "OOM")
        partial = block("partial-start")
        mark(partial)
        atomic_json(j.attempt(partial) / "started/1", dict(rank=1, generation=1))
        unknown = block("unknown")
        numeric = block("numeric")
        folder = j.attempt(numeric)
        atomic_json(folder / "node-1.json", dict(reason="rank 0 exited 1", request=dict(chips=2)))
        (folder / "rank-2.log").write_text("FloatingPointError: nonfinite")
        (folder / "rank-0.log").write_text("Out of memory")
        op = j.transition(claim("operator"), "blocked", reason="rank_failure")
        atomic_json(j.attempt(op) / "application-r3.json", dict(task="operator", generation=1, rank=3, rc=1))
        (j.attempt(op) / "rank-3.log").write_text("call aclnnEmbedding failed error code 561103")
        j.transition(j.get("dependency"), "blocked", reason="dependency_failed")
        j.start_group(claim("active"))

    def cli(*args, rc=0, stdin=None):
        p = subprocess.run([PY, *map(str, args)], cwd=tmp, input=stdin, capture_output=True, text=True, timeout=30)
        assert p.returncode == rc, (args, p.stdout, p.stderr)
        return p.stdout

    job = root / "job.py"
    listing = [job, "errors", "--by-reason"] if native else [helper, "--list"]
    retry = [job, "retry"] if native else [helper]
    assert len(json.loads(cli(job, "errors", "--json"))) == 24
    report = json.loads(cli(*listing, "--json"))
    assert not report["read_errors"]
    groups = report["groups"]
    assert {k: len(v) for k, v in groups.items()} == {
        gate: 27, "OOM": 1, "OOM+" + gate: 1, gate + "+rank_started": 1, "unknown": 1,
        "OPERATOR": 1, "NUMERIC": 1, "dependency_failed": 1}
    assert json.loads(cli(helper, "--list", "--json")) == report
    wrong_host = subprocess.run([PY, *retry, "--reason", "OOM", "--yes", "--json"], cwd=tmp,
                                env=dict(os.environ, RUNQ_AUTHORITY_HOME=str(tmp / "other-host")),
                                capture_output=True, text=True, timeout=30)
    refused = json.loads(wrong_host.stdout)
    assert wrong_host.returncode == 1 and not refused["retried"] and not refused["skipped"]
    assert len(refused["failed"]) == 1 and refused["failed"][0]["task"] == "oom"
    menu = list(groups).index(gate) + 1
    assert "已取消" in cli(*retry, stdin=f"{menu}\nn\n")
    assert all(j.get(name)["state"] == "blocked" for name in gates)

    # Confirm one displayed list while other operators retry, new work fails, and late evidence arrives.
    with subprocess.Popen([PY, *retry, "--reason", gate], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE, text=True) as p:
        try:
            for line in p.stdout:
                if f"本次选中 {gate} 共 27 项" in line:
                    break
            else:
                raise AssertionError("no selection prompt: " + p.stderr.read())
            cli(job, "retry", gates[0], "--generation", 1)
            with operator_turn(state):
                mark(block(gates[0]))
                assert j.get(gates[0])["generation"] == 2
                event(j.get(gates[1]), "OOM")
                mark(block("joins-later"))
            output, error = p.communicate("y\n", timeout=30)
            assert p.returncode == 0 and "已重派 25  已变化跳过 2  操作失败 0" in output, (output, error)
        finally:
            if p.poll() is None:
                p.kill()
    assert j.get("active")["state"] == "running"
    for name in gates[2:]:
        h = j.get(name)
        assert (h["generation"], h["state"], h["required_labels"]) == (1, "pending", {"release_picker": "1"})
    after = json.loads(cli(*listing, "--json"))["groups"]
    assert {(c["task"], c["generation"]) for c in after[gate]} == {(gates[0], 2), ("joins-later", 1)}
    assert {c["task"] for c in after["OOM+" + gate]} == {"mixed", gates[1]}
    assert len(json.loads(cli(*retry, "--reason", gate, "--yes", "--json"))["retried"]) == 2
    assert json.loads(cli(*retry, "--reason", gate, "--yes", "--json"))["retried"] == []
    assert {c["task"] for c in json.loads(cli(job, "errors", "--json"))} == {
        "oom", "mixed", "partial-start", "unknown", "numeric", "operator", "dependency", gates[1]}

    # Invalid evidence is reported independently while a known, unrelated category can still be retried.
    atomic_json(j.attempt(unknown) / "error-r0.json", dict(task="other", generation=1, rank=0, category="OOM"))
    report = json.loads(cli(*retry, "--reason", "OOM", "--yes", "--json", rc=1))
    assert len(report["read_errors"]) == 1 and report["read_errors"][0][0] == "unknown"
    assert [r["task"] for r in report["retried"]] == ["oom"]
    print(f"{'packaged job.py' if native else 'frozen 004 sidecar'}: 27 timeouts across pages, 25 retried, "
          "2 changed, mixed/numeric/unknown separated, current-generation OOM and duplicate replay passed")


def test_packaged_retry_by_reason(tmp_path):
    out = tmp_path / "dist"
    command = [PY, ROOT / "scripts/pack_site.py", "--project", ROOT / "examples/remote-site/app",
               "--spec", ROOT / "examples/remote-site/workload.json", "--revision", "1",
               "--coordinated", "--output", out]
    if "TIDE_SITE_TEST_RUNQ_MANIFEST" in os.environ:
        command.extend(["--runq-manifest", os.environ["TIDE_SITE_TEST_RUNQ_MANIFEST"]])
    subprocess.run(command, check=True, capture_output=True)
    subprocess.run([PY, "-I", __file__, out / "site-update-001.pyz", tmp_path, "native"], check=True, timeout=90)


def test_current_site_without_upgrading(tmp_path):
    import pytest
    default = Path.home() / "Downloads/tide-r4-f0589ec0de92-004/components/site-update-004.pyz"
    component = Path(os.environ.get("TIDE_R4_004_PYZ", default))
    if not component.is_file() and "TIDE_R4_004_PYZ" not in os.environ:
        pytest.skip("设 TIDE_R4_004_PYZ 可复核现场冻结 004")
    assert hashlib.sha256(component.read_bytes()).hexdigest() == "773f6f4acabc80f5c5fcf2dc5fc8e238daf73b2f94558c80633b94f3b79a7d97"
    subprocess.run([PY, "-I", __file__, component, tmp_path, "sidecar"], check=True, timeout=90)


if __name__ == "__main__":
    replay(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3] == "native")
