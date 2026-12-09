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
        self.job()
        self.assertEqual(
            json.loads(self.job("task", "score", "--json"))["state"], "accepted"
        )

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
        (self.root / "current/app/score.py").write_text("different")
        self.assertIn("differs", self.job("verify", ok=False))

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
