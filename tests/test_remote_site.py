import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import unittest

REPO = Path(__file__).resolve().parents[1]
PACK = REPO / "scripts/pack_site.py"
EX = REPO / "examples/remote-site"
PY = sys.executable


class Field(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.app = self.tmp / "app"
        shutil.copytree(EX / "app", self.app)
        self.out = self.tmp / "distribution"
        self.root = self.tmp / "site"
        self.env = dict(
            os.environ, ASCEND_VISIBLE_DEVICES="", ASCEND_RT_VISIBLE_DEVICES="-1"
        )
        self.raw = json.loads((EX / "workload.json").read_bytes())

    def call(self, *args, ok=True):
        p = subprocess.run(
            [str(x) for x in args],
            env=self.env,
            text=True,
            capture_output=True,
            timeout=60,
        )
        if ok:
            self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        else:
            self.assertNotEqual(p.returncode, 0, p.stdout)
        return p.stdout if ok else p.stderr

    def pack(self, revision, owners=None):
        more = []
        if revision == 1:
            spec = self.tmp / "work.json"
            spec.write_text(json.dumps(self.raw))
            more = ["--spec", spec]
            if owners:
                path = self.tmp / "owners.json"
                path.write_text(json.dumps(owners))
                more += ["--owners", path]
        else:
            more = ["--base-manifest", self.out / "base.json"]
        return self.call(
            PY,
            PACK,
            "--project",
            self.app,
            "--revision",
            revision,
            "--output",
            self.out,
            "--implementation",
            "test-trajectory",
            *more,
        )

    def install(self, n, root=None):
        root = root or self.root
        base = ["--base", self.out / "site-base.zip"] if n == 1 else []
        self.call(PY, self.out / f"site-update-{n:03}.pyz", "--root", root, *base)

    def job(self, *args, root=None, ok=True):
        return self.call(PY, (root or self.root) / "job.py", *args, ok=ok)

    def test_normal_entries_two_stations_and_bounded_result(self):
        self.raw["objective"] = dict(mode="first-results", prefer=["score"])
        compiler = shutil.which("c++")
        self.assertIsNotNone(compiler)
        native = self.tmp / "score.cc"
        native.write_text(
            '#include <cstdlib>\n#include <fstream>\nint main(){ std::ofstream out(std::getenv("TIDE_SITE_RESULT")); out<<"{\\"tokens\\":3}"; return !out; }\n'
        )
        self.call(compiler, native, "-o", self.app / "native")
        self.raw["tasks"].append(
            dict(
                id="native",
                metadata=dict(result_fields=["tokens"]),
                variants=[
                    dict(
                        id="cpu",
                        backend="cpu",
                        threads=1,
                        ram_mib=32,
                        argv=["./native"],
                    )
                ],
            )
        )
        self.pack(1, {"score": "local", "native": "target"})
        self.pack(3)
        returns = []
        for site in ("local", "target"):
            root = self.tmp / site
            self.install(1, root)
            self.install(3, root)
            self.install(3, root)
            self.job(
                "run",
                "--site",
                site,
                "--state-dir",
                self.tmp / (site + "-state"),
                "--checkpoint-dir",
                self.tmp / (site + "-ckpt"),
                "--train_url",
                "unused",
                root=root,
            )
            summary = json.loads(self.job("status", "--json", root=root))
            self.assertEqual(summary["counts"], {"accepted": 1})
            out = self.tmp / (site + ".json")
            returns.append(out)
            self.job("results", "--output", out, root=root)
        combined = self.tmp / "merged.json"
        self.job(
            "merge",
            *returns,
            returns[0],
            "--output",
            combined,
            root=self.tmp / "target",
        )
        data = json.loads(combined.read_bytes())
        self.assertEqual(data["tasks"]["score"]["optimizer_steps"], 4)
        self.assertAlmostEqual(
            sum(b["tokens"] * b["mean"] for b in data["tasks"]["score"]["nll"]) / 4,
            data["tasks"]["score"]["fields"]["nll"],
        )
        self.assertEqual(data["tasks"]["native"]["fields"], {"tokens": 3})
        self.assertIsNone(data["tasks"]["native"]["optimizer_steps"])
        self.assertLess(combined.stat().st_size, 8192)
        self.job(
            "merge",
            returns[1],
            "--output",
            combined,
            root=self.tmp / "target",
            ok=False,
        )
        corrupted = json.loads(returns[0].read_bytes())
        corrupted["tasks"]["score"]["optimizer_steps"] = 99
        returns[0].write_text(json.dumps(corrupted))
        self.job(
            "merge", *returns, "--output", combined, root=self.tmp / "target", ok=False
        )

    def test_reject_incompatible_update_before_activation_and_accept_explicit_repair(self):
        self.pack(1)
        self.install(1)
        self.job("check")
        previous = (self.root / "current").resolve()
        with (self.app / "score.py").open("a") as f:
            f.write("\n# compatible edit\n")
        common = [PY, PACK, "--project", self.app, "--output", self.out]
        self.call(*common, "--revision", 2, "--base-manifest", self.out / "base.json")
        msg = self.call(PY, self.out / "site-update-002.pyz", "--root", self.root, ok=False)
        self.assertIn("current=test-trajectory", msg)
        self.assertIn("incoming=", msg)
        self.assertEqual((self.root / "current").resolve(), previous)
        self.assertIn("INSTALL", self.job("startup"))
        self.call(*common, "--revision", 3, "--compatible-with", self.out / "site-update-001.pyz")
        self.install(3)
        self.assertEqual(json.loads(self.job("check", "--json"))["status"], "ready")
        self.assertEqual(json.loads(self.job("version", "--json"))["implementation"], "test-trajectory")
        site = self.root / "state/site.json"
        site.write_text(json.dumps(dict(json.loads(site.read_bytes()), implementation="unexpected")))
        self.assertIn("unexpected", self.call(PY, self.out / "site-update-003.pyz", "--root", self.root, ok=False))
        self.job("check", ok=False)
        self.assertIn("site.json", self.job("startup"))

    def test_resource_grant_and_idle_reasons(self):
        task = self.raw["tasks"][0]
        task["variants"].append(dict(task["variants"][0], id="accelerated", backend="npu", hbm_mib=64))
        mock = self.tmp / "npu-smi"
        marker = self.tmp / "called"
        mock.write_text('#!/bin/sh\ntouch "$SITE_TEST_MARKER"\necho "NPU ID Chip ID Chip Logic ID Chip Phy-ID Chip Name"\necho "7 0 0 7 Ascend 910B1"\n')
        mock.chmod(0o755)
        self.env.update(PATH=str(self.tmp) + ":" + self.env["PATH"], SITE_TEST_MARKER=str(marker))
        self.pack(1)
        self.install(1)
        self.assertEqual(json.loads(self.job("run", "--json"))["outcome"], "complete")
        self.assertFalse(marker.exists())
        self.env.update(ASCEND_VISIBLE_DEVICES="7", ASCEND_RT_VISIBLE_DEVICES="0")
        data = json.loads(self.job("check", "--json"))
        self.assertEqual(data["devices"], [[7, 0, 0, 7]])
        self.assertTrue(marker.exists())
        self.root, self.out = self.tmp / "wide", self.tmp / "wide-dist"
        task["variants"].pop()
        task["variants"][0]["threads"] = 1000000
        self.pack(1)
        self.install(1)
        self.assertEqual(json.loads(self.job("run", "--json", "--idle-seconds", 1))["outcome"], "instance_idle")
        self.assertIn("host_threads_or_ram", self.job("task", "score"))
        self.assertIn("decision_at", json.loads(self.job("task", "score", "--json")))
        task["variants"][0].update(backend="npu", hbm_mib=64)
        self.root, self.out = self.tmp / "gpu", self.tmp / "gpu-dist"
        self.pack(1)
        self.install(1)
        self.assertIn("DEVICE", self.job("check", "--cpu-only", ok=False))
        self.assertIn("DEVICE", self.job("startup"))

    def test_group_shared_and_relocated_mount_and_foreign_result(self):
        self.root.mkdir(mode=0o700)
        self.root.chmod(0o2770)
        old_mask = os.umask(0o077)
        self.addCleanup(os.umask, old_mask)
        self.pack(1)
        self.install(1)
        state = self.root / "state"
        self.job("run", "--checkpoint-dir", self.root / "weights")
        for path in (self.root / "locations.json", state / "site.json", state / "view/batch.json",
                     next((state / "transitions").iterdir())):
            self.assertEqual(path.stat().st_mode & 0o777, 0o660, path)
        self.assertEqual((state / "transitions").stat().st_mode & 0o2777, 0o2770)
        self.assertTrue((self.root / "current/entry.py").stat().st_mode & 0o040)
        self.assertEqual((self.root / "current").stat().st_mode & 0o050, 0o050)
        mounted = self.tmp / "other-mount"
        self.root.rename(mounted)
        self.assertEqual(json.loads(self.job("status", "--json", root=mounted))["outcome"], "complete")
        self.assertEqual(json.loads(self.job("task", "score", "--json", root=mounted))["state"], "accepted")
        out = self.tmp / "original.json"
        self.job("results", "--output", out, root=mounted)
        self.raw["id"] = "different-batch"
        self.out = self.tmp / "foreign-dist"
        self.pack(1)
        self.install(1)
        reason = self.job("merge", out, "--output", self.tmp / "wrong.json", ok=False)
        self.assertIn("different-batch", reason)
        self.assertIn("language-score-example", reason)
        self.assertFalse((self.tmp / "wrong.json").exists())

    def test_checkpoint_prefix_and_process_loss(self):
        path = self.app / "score.py"
        code = path.read_text().replace(
            "metrics.save()\n",
            '    if step==3 and env["RUNQ_GENERATION"]=="1":\n        os.kill(os.getpid(),9)\nmetrics.save()\n',
        )
        path.write_text(code)
        self.pack(1)
        self.install(1)
        self.job()
        out = self.tmp / "score.json"
        self.job("results", "--output", out)
        d = json.loads(out.read_bytes())["tasks"]["score"]
        self.assertEqual((d["generation"], d["optimizer_steps"]), (2, 4))
        self.assertEqual(sum(r["tokens"] for r in d["nll"]), 4)
        # A mount-only client can follow the accepted checkpoint ancestry under a new absolute name.
        relocated = self.tmp / "second-mount"
        self.root.rename(relocated)
        self.job("results", "--output", out, root=relocated)
        self.assertEqual(json.loads(out.read_bytes())["tasks"]["score"], d)

    def test_scientific_validation_at_start_and_export(self):
        task = self.raw["tasks"][0]
        task["metadata"] = dict(result_fields=["tokens", "nll"], result_equals={"tokens": 4})
        self.pack(1)
        self.install(1)
        self.job()
        product = next((self.root / "state/attempts").glob("*/*/result-r0.json"))
        for invalid in ({}, {"nll": None, "tokens": 4}, {"nll": float("nan"), "tokens": 4},
                        {"nll": 1.0, "tokens": 3}):
            product.write_text(json.dumps(invalid))
            self.job("results", "--output", self.tmp / "invalid.json", ok=False)
            self.assertFalse((self.tmp / "invalid.json").exists())
        self.raw["tasks"] = []
        for name, metadata in (("prepare", {"result_kind": "execution"}), ("science", task["metadata"])):
            self.raw["tasks"].append(dict(id=name, metadata=metadata, variants=[
                dict(id="cpu", backend="cpu", threads=1, ram_mib=16, argv=["true"])]))
        self.out, self.root = self.tmp / "exec-dist", self.tmp / "exec-site"
        self.pack(1)
        self.install(1)
        done = json.loads(self.job("run", "--json"))
        self.assertEqual((done["outcome"], done["counts"]), ("blocked", {"accepted": 1, "blocked": 1}))
        proc = subprocess.run([PY, self.root / "job.py", "--fail-on-blocked"], env=self.env, capture_output=True)
        self.assertEqual(proc.returncode, 3)
        self.assertIn("scientific result", self.job("errors"))

    def test_only_one_diagnostic_and_startup_evidence(self):
        task = self.raw["tasks"][0]
        task.update(restart="from-start", max_attempts=1)
        task["metadata"]["diagnostic"] = dict(seconds=4, steps=1, argv=[PY, "probe.py"])
        (self.app / "score.py").write_text(
            'raise RuntimeError("backward Out of memory Tried to allocate 6.97 GiB 2.44 GiB free")'
        )
        (self.app / "probe.py").write_text(
            'raise FloatingPointError("nan detected at attention.block3")'
        )
        self.pack(1)
        self.install(1)
        self.job()
        row = json.loads(self.job("errors", "--json"))[0]
        self.assertEqual((row["generation"], row["state"]), (2, "blocked"))
        self.assertIn("attention.block3", row["short"])
        first_event = next((self.root / "state/attempts").glob("*/1/error-r0.json"))
        self.assertEqual(json.loads(first_event.read_bytes())["scheduler_evidence"], "reported")
        records = [json.loads(p.read_bytes()) for p in (self.root / "state/transitions").iterdir()]
        self.assertIn("unobserved_oom", {x.get("observation") for record in records
                                        for x in record.get("observations", [])})
        self.assertEqual(
            len(list((self.root / "state/debug/signatures").glob("*.json"))), 1
        )
        self.job()
        self.assertEqual(
            json.loads(self.job("task", "score", "--json"))["generation"], 2
        )
        msg = self.job(
            "check",
            "--probe",
            PY,
            "-c",
            'raise RuntimeError("aclnnEmbedding missing 561103")',
            ok=False,
        )
        self.assertIn("OPERATOR", msg)
        self.assertTrue(
            any(
                "561103" in f.read_text()
                for f in (self.root / "state/startup").glob("*.json")
            )
        )

        self.assertIn("561103", self.job("startup"))
        self.assertIn("6.97", self.job("task", "score", "--generation", "1"))
        old = (self.root / "current").resolve()
        shutil.copyfile(EX / "app/score.py", self.app / "score.py")
        self.pack(3)
        self.install(3)
        self.job("retry", "score", "--generation", "1", ok=False)
        self.job("retry", "score", "--generation", "2")
        self.call(
            PY, old / "entry.py", "--root", self.root, "run", "--idle-seconds", "1"
        )
        self.assertEqual(
            json.loads(self.job("task", "score", "--json"))["state"], "pending"
        )
        self.assertIn("最低程序版=3", self.job("task", "score"))
        self.job()
        self.assertEqual(
            json.loads(self.job("task", "score", "--json"))["state"], "accepted"
        )

    def test_diagnostic_queue_handover_and_manual_retry_race(self):
        from unittest.mock import patch

        task = self.raw["tasks"][0]
        task["metadata"]["diagnostic"] = dict(
            seconds=1, steps=1, argv=[PY, "-u", "-c",
                "import os,time; print('diagnostic-only',os.environ['TIDE_SITE_DIAGNOSTIC_STEPS']); time.sleep(20)"]
        )
        self.pack(1)
        self.install(1)
        self.job("check")
        runtime = self.root / "current"
        for path in (runtime, runtime / "runq"):
            sys.path.insert(0, str(path))
            self.addCleanup(sys.path.remove, str(path))
        from entry import diagnostic_queue
        from runqlib.shared_io import atomic_json
        from runqlib.work_ledger import Journal

        state = self.root / "state"
        j = Journal(state)
        def claim(head, name, transfer=False):
            decision = dict(variant="cpu", start_fence=True, parts=[dict(node=name, labels={"program": "1"})])
            return j.claim(head, name, decision, transfer=transfer)

        first = claim(j.get("score"), "a")
        self.assertTrue(j.start_group(first))
        blocked = j.transition(j.get("score"), "blocked", reason="application_failure")
        candidate = state / "debug/pending/one.json"
        atomic_json(candidate, dict(task="score", generation=1, signature="same-family"))
        authorize = j.inspect
        def manual_wins(expected, spec, **kwargs):
            j.retry("score", expected["generation"])
            return authorize(expected, spec, **kwargs)

        with patch.object(j, "inspect", side_effect=manual_wins):
            self.assertFalse(diagnostic_queue(j, 1))
        self.assertFalse(j.get("score").get("inspection"))
        second = claim(j.get("score"), "a")
        j.transition(second, "blocked", reason=blocked["reason"])
        atomic_json(candidate, dict(task="score", generation=2, signature="same-family"))
        self.assertTrue(diagnostic_queue(j, 1))
        queued = claim(j.get("score"), "a")
        new = claim(queued, "b", transfer=True)
        self.assertTrue(j.start_group(new))
        area = j.attempt(new)
        area.mkdir(parents=True, exist_ok=True)
        env = dict(self.env, RUNQ_TASK="score", RUNQ_GENERATION=str(new["generation"]),
                   RUNQ_RANK="0", RUNQ_WORLD_SIZE="1", RUNQ_VARIANT="cpu",
                   RUNQ_ATTEMPT_DIR=str(area), RUNQ_WORKLOAD=str(state))
        cmd = [PY, runtime / "rank.py", "echo", "formal-command"]
        rc = subprocess.run(cmd, env=env, capture_output=True, timeout=8)
        self.assertEqual(rc.returncode, 124)
        self.assertIn("diagnostic-only 1", (area / "rank-0.log").read_text().splitlines())
        receipt = (area / "application-r0.json").read_bytes()
        self.assertTrue(json.loads(receipt)["diagnostic"])
        self.assertNotEqual(subprocess.run(cmd, env=env, capture_output=True, timeout=8).returncode, 0)
        self.assertEqual((area / "application-r0.json").read_bytes(), receipt)

        j.transition(j.get("score"), "blocked", reason="inspection_owner_lost")
        formal = claim(j.retry("score", new["generation"]), "a")
        self.assertTrue(j.start_group(formal))
        bad = j.attempt(formal)
        bad.mkdir(parents=True, exist_ok=True)
        rc = subprocess.run(cmd, env=dict(env, RUNQ_GENERATION=str(formal["generation"]),
                            RUNQ_ATTEMPT_DIR=str(bad), RUNQ_INSPECTION="1", RUNQ_INSPECTION_SPEC="null"),
                            capture_output=True, timeout=8)
        self.assertNotEqual(rc.returncode, 0)
        self.assertEqual(json.loads((bad / "error-r0.json").read_bytes())["category"], "DIAGNOSTIC")
        self.assertNotIn("formal-command", (bad / "rank-0.log").read_text())

    def test_zip64_base_with_central_directory_beyond_four_gib(self):
        import zipfile

        self.pack(1)
        sparse = self.tmp / "big-base.zip"
        with (
            zipfile.ZipFile(self.out / "site-base.zip") as src,
            zipfile.ZipFile(sparse, "w", allowZip64=True) as dst,
        ):
            for name in src.namelist():
                dst.writestr(name, src.read(name))
            dst.start_dir = (1 << 32) + 4096
        self.assertGreater(sparse.stat().st_size, 1 << 32)
        self.call(
            PY, self.out / "site-update-001.pyz", "--root", self.root, "--base", sparse
        )
        self.assertEqual(json.loads(self.job("verify", "--json"))["status"], "PASS")

    def test_interrupted_install_and_two_participant_check(self):
        import importlib.util
        from unittest.mock import patch

        self.pack(1)
        self.install(1)
        self.pack(3)
        spec = importlib.util.spec_from_file_location(
            "project_installer", REPO / "scripts/remote_site/install.py"
        )
        installer = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(installer)
        replace = os.replace

        def fail(src, dst):
            if Path(dst) == self.root / "job.py":
                raise InterruptedError("simulated loss at activation")
            return replace(src, dst)

        with (
            patch.object(installer.os, "replace", side_effect=fail),
            self.assertRaises(InterruptedError),
        ):
            installer.install(self.out / "site-update-003.pyz", self.root)
        self.install(3)
        self.assertEqual(json.loads(self.job("verify", "--json"))["status"], "PASS")
        args = [
            PY,
            self.root / "job.py",
            "check-share",
            "--round",
            "two",
            "--wait",
            "12",
            "--json",
        ]
        with subprocess.Popen(
            args,
            env=self.env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        ) as peer:
            ours = json.loads(
                self.job("check-share", "--round", "two", "--wait", "12", "--json")
            )
            out, err = peer.communicate(timeout=18)
            self.assertEqual(peer.returncode, 0, err)
            self.assertEqual(
                (ours["status"], json.loads(out)["status"]), ("SAME_HOST", "SAME_HOST")
            )
        self.assertIn("round", self.job("check-share", "--round", "two", "--wait", "2", ok=False))
        (self.root / "current/app/score.py").write_text("different")
        self.assertIn("differs", self.job("verify", ok=False))
        self.assertIn("differs", self.call(PY, self.out / "site-update-003.pyz", "--root", self.root, ok=False))

    def test_weighted_rank_windows_and_native_manifest(self):
        from unittest.mock import patch

        sys.path.insert(0, str(REPO / "scripts/remote_site"))
        self.addCleanup(sys.path.remove, str(REPO / "scripts/remote_site"))
        import site_metrics
        from results import trajectory

        rows = []
        for i, (count, loss) in enumerate(((1, 1.0), (3, 3.0))):
            with patch.dict(
                os.environ, {"RUNQ_ATTEMPT_DIR": str(self.tmp), "RUNQ_RANK": str(i)}
            ):
                meter = site_metrics.Training(64, windows=1)
                meter.record(
                    step=1, end_token=4, tokens=count, nll=loss, batch=4, seconds=0.1
                )
                meter.save()
            rows.append(
                json.loads((self.tmp / f"metrics/final-r{i}.json").read_bytes())
            )
        parts = [(self.tmp, rows, dict(world=2), None)]
        summary = trajectory(parts)
        self.assertEqual(
            (summary["nll"][0]["mean"], summary["spikes"][0]["rank"]), (2.5, 1)
        )
        self.assertIsNone(
            trajectory([(self.tmp, [rows[0], None], dict(world=2), None)])[
                "optimizer_steps"
            ]
        )
        rows[1]["rank"] = 0
        with self.assertRaises(ValueError):
            trajectory(parts)
        self.pack(1)
        self.install(1)
        sys.path.insert(0, str(self.root / "current/runq"))
        self.addCleanup(sys.path.remove, str(self.root / "current/runq"))
        from runqlib.work_ledger import checkpoint

        folder = self.tmp / "native-attempt"
        src = self.tmp / "weights"
        src.write_bytes(b"shard")
        stored = checkpoint(folder, 2, "v", 0, 1, 7, src)
        rank = stored["ranks"][0]
        site_metrics.write(
            folder / "metrics/native-7.json",
            dict(plan="p", case="c", ranks=[dict(generation=2, sha256=rank["sha256"])]),
        )
        with patch.dict(
            os.environ,
            {"RUNQ_RESUME_MANIFEST": stored["manifest"], "RUNQ_WORLD_SIZE": "1"},
        ):
            site_metrics.restore_native(self.tmp / "next", "p", "c")
            data = json.loads((self.tmp / "next/resume.json").read_bytes())
            self.assertEqual(Path(data["ranks"][0]["path"]).read_bytes(), b"shard")
            with self.assertRaises(ValueError):
                site_metrics.restore_native(self.tmp / "wrong", "p", "other")

    def test_old_rank_survives_skipped_updates(self):
        path = self.app / "score.py"
        path.write_text(
            'import os,time\nfrom pathlib import Path\nflag=Path(os.environ["TIDE_SITE_ROOT"])/"release"\nwhile not flag.exists(): time.sleep(.05)\n'
            + path.read_text()
        )
        self.pack(1)
        self.install(1)
        proc = subprocess.Popen(
            [PY, self.root / "job.py"],
            env=self.env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        try:
            until = time.monotonic() + 35
            while not list(
                (self.root / "state/attempts").glob("*/*/application-r0.json")
            ):
                if proc.poll() is not None or time.monotonic() > until:
                    self.fail("rank never started")
                time.sleep(0.1)
            self.pack(3)
            self.install(3)
            self.assertEqual(json.loads(self.job("version", "--json"))["revision"], 3)
            (self.root / "release").touch()
            out, err = proc.communicate(timeout=30)
            self.assertEqual(proc.returncode, 0, out + err)
            dest = self.tmp / "result.json"
            self.job("results", "--output", dest)
            self.assertEqual(
                json.loads(dest.read_bytes())["tasks"]["score"]["program_revision"], 1
            )
        finally:
            (self.root / "release").touch()
            if proc.poll() is None:
                proc.terminate()
            proc.communicate(timeout=10)


if __name__ == "__main__":
    unittest.main()
