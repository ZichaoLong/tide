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

    def pack(self, revision, owners=None, *, coordinated=False):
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
        if self.env.get("TIDE_SITE_TEST_RUNQ_MANIFEST"):
            more += ["--runq-manifest", self.env["TIDE_SITE_TEST_RUNQ_MANIFEST"]]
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
            *(["--coordinated"] if coordinated else []),
            *more,
        )

    def install(self, n, root=None):
        root = root or self.root
        base = ["--base", self.out / "site-base.zip"] if n == 1 else []
        self.call(PY, self.out / f"site-update-{n:03}.pyz", "--root", root, *base)

    def test_release_bytes_repeat_across_directories_and_source_mtimes(self):
        self.pack(1)
        first = self.out
        self.out = self.tmp / "second"
        for path in self.app.iterdir():
            os.utime(path, (946684800, 946684800))
        self.pack(1)
        for filename in ("site-base.zip", "site-update-001.pyz"):
            self.assertEqual((first / filename).read_bytes(), (self.out / filename).read_bytes())

    def job(self, *args, root=None, ok=True):
        return self.call(PY, (root or self.root) / "job.py", *args, ok=ok)

    def test_r5_help_prioritizes_field_commands_without_starting_an_instance(self):
        self.raw["id"] = "tide-r5-help-test"
        self.pack(1)
        self.install(1)
        paths = set(self.root.rglob("*"))
        quick = self.job("--help")
        for flag in ("help", "-h"):
            self.assertEqual(self.job(flag), quick)
        self.assertEqual(self.job("now", "--help"), quick)
        self.assertEqual(self.job("coordinator", "--install-service", "--help"), quick)
        self.assertEqual([line.split()[0] for line in quick.splitlines()[1:5]], ["now","probes","groups","group"])
        self.assertLessEqual(len(quick.splitlines()), 20)
        self.assertIn("group mix", quick)
        self.assertIn("oom", quick)
        self.assertIn("storage", quick)
        for text in ("running", "errors --by-reason", "task", "startup", "service logs", "export --group E --only", "--help-all"):
            self.assertIn(text, quick)
        self.assertNotIn("entry.py", quick)
        full = self.job("--help-all")
        for text in ("job.py", "coordinator", "--install-service", "--generation", "--checkpoint-dir", "--through"):
            self.assertIn(text, full)
        self.assertEqual(set(self.root.rglob("*")), paths)

    def test_generic_site_help_keeps_all_arguments(self):
        self.pack(1)
        self.install(1)
        full = self.job("--help")
        self.assertIn("--checkpoint-dir", full)
        self.assertNotIn("R5 常用命令", full)
        self.assertEqual(full, self.job("help"))
        self.assertEqual(full, self.job("--help-all"))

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
        if self.env.get("TIDE_SITE_TEST_RUNQ_MANIFEST"):
            common += ["--runq-manifest", self.env["TIDE_SITE_TEST_RUNQ_MANIFEST"]]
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

    def test_task_reads_older_rank_failures_without_a_site_error_summary(self):
        self.pack(1)
        self.install(1)
        self.job("check")
        runtime = str(self.root / "current/runq")
        sys.path.insert(0, runtime)
        self.addCleanup(sys.path.remove, runtime)
        from runqlib.shared_io import atomic_json
        from runqlib.work_ledger import Journal

        j = Journal(self.root / "state")
        decision = dict(variant="cpu", start_fence=True, parts=[dict(node="one")])
        first = j.claim(j.get("score"), "one", decision)
        atomic_json(j.attempt(first) / "prelaunch-return.json", dict(reason="coordinator_start_timeout"))
        second = j.claim(j.transition(first, "pending"), "one", decision)
        j.transition(second, "blocked", reason="rank 1 exited 1")
        area = j.attempt(second)
        atomic_json(area / "node-0.json", dict(id=19, state="failed", reason="rank 1 exited 1"))

        self.assertIn("coordinator_start_timeout", self.job("task", "score", "--generation", 1))
        self.assertIn("节点队列编号 19", self.job("task", "score", "--generation", 2))
        past = json.loads(self.job("task", "score", "--detail", "--json"))
        self.assertEqual([r["g"] for r in past["history"]], [1, 2])
        self.assertIn("恢复/进度", self.job("task", "score", "--detail"))
        self.job("task", "score", "--quota-gib", 1, ok=False)
        self.job("task", "score", "--repair", ok=False)
        (area / "rank-1.log").write_text("backward Out of memory Tried to allocate 6.97 GiB")
        detail = self.job("task", "score", "--generation", 2)
        self.assertIn("r1 backward OOM need=6.97gib", detail)
        self.assertIn(str(area), detail)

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

    def test_rolling_field_entry_returns_and_hot_release(self):
        import gzip
        import hashlib

        def task(name, stage):
            return dict(id=name, metadata=dict(result_fields=["observed"], r4=dict(stage=stage, model_id=name)),
                        variants=[dict(id="cpu", backend="cpu", threads=1, ram_mib=32,
                                       argv=["python3", "work.py"])])

        def package(number, step, directory=None):
            directory = directory or self.out
            source = self.tmp / ("change-" + str(number) + ".json")
            source.write_text(json.dumps(step))
            parent = (["--previous-policy", self.out / f"site-policy-{number - 1:03}.json"] if number > 1 else [])
            self.call(PY, PACK, "--policy", source, "--compatible-with", self.out / "site-update-001.pyz",
                      "--output", directory, *parent)
            return directory / f"site-policy-{number:03}.json"

        def wait_for(check, proc):
            deadline = time.monotonic() + 40
            while not check():
                if proc.poll() is not None:
                    self.fail("participant exited: " + str(proc.communicate()))
                if time.monotonic() >= deadline:
                    details = self.job("status", "--json") + self.job("errors", "--json")
                    self.fail("site did not reach expected state: " + details)
                time.sleep(.15)

        self.raw.update(rolling=True, tasks=[task("old", "early"), task("stopped", "early")])
        (self.app / "work.py").write_text(
            'import os,json,time\nfrom pathlib import Path\n'
            'if os.environ["RUNQ_TASK"] in ("old","stopped"):\n'
            '    while not (Path(os.environ["TIDE_SITE_ROOT"])/"release").exists(): time.sleep(.05)\n'
            'Path(os.environ["TIDE_SITE_RESULT"]).write_text(json.dumps({"observed": 1}))\n')
        (self.app / "r4_decisions.py").write_text(
            'from pathlib import Path\nfrom runqlib.work_ledger import Journal\n'
            'from site_metrics import write\nfrom site_workload import project\n'
            'from policy import future_priority, priority_rules\n'
            'STAGES=["early","late","empty"]\n'
            'def stage_pending(state,stage):\n'
            '    return ["selection"] if stage in (None,"late") and not (state/"r4-decisions/chosen.json").exists() else []\n'
            'def advance(root,state,program):\n'
            '    j=Journal(state)\n'
            '    if "new" not in j.config["tasks"] or j.get("new")["state"]!="accepted": return 0\n'
            '    if "automatic" not in j.config["tasks"]:\n'
            '        t=' + repr(task("automatic","late")) + '\n'
            '        t["priority"]=future_priority(t,priority_rules(state,j.plan()))\n'
            '        add=project(dict(tasks=[t],rolling=True),{"automatic":"site"},"site","test-trajectory")["tasks"]\n'
            '        j.revise(dict(id="science-selection",base=j.plan()["revision"],add=add))\n'
            '        return 1\n'
            '    write(state/"r4-decisions/chosen.json",{"selected":"automatic"})\n'
            '    return 0\n')
        self.pack(1)
        self.install(1)
        self.job("check", "--cpu-only")
        offline = self.tmp / "offline"
        self.install(1, offline)
        early = self.tmp / "early.json.gz"
        final = self.tmp / "final.json.gz"
        ledger = self.tmp / "ledger.json.gz"
        self.job("snapshot", "--output", early)
        self.assertIn("科研裁决", self.job("seal", "--output", final, ok=False))
        self.assertFalse(final.exists())
        self.job("snapshot", "--stage", "empty", "--output", self.tmp / "empty.json")
        self.job("snapshot", "--stage", "typo", "--output", self.tmp / "invalid.json", ok=False)
        self.job("import", early, "--output", ledger, root=offline)
        (self.app / "work.py").write_text((self.app / "work.py").read_text().replace('"observed": 1', '"observed": 3'))
        self.pack(3)
        policy1 = package(1, dict(add=[task("new","late"), task("retired","late")], defer=["retired"]))
        policy2 = package(2, dict(withdraw_where=[dict(model_id=["retired","stopped"])],
                                  prioritize_where=[dict(where=dict(stage="late"), priority=51)]))
        proc = subprocess.Popen([PY, self.root / "job.py", "--cpu-only", "--idle-seconds", "6"],
                                env=self.env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        try:
            wait_for(lambda: len(list((self.root / "state/attempts").glob("*/*/application-r0.json"))) == 2, proc)
            self.job("apply", self.out / "site-update-003.pyz")
            stale = json.loads(self.job("apply", self.out / "site-update-001.pyz"))
            self.assertEqual((stale["action"], stale["active_revision"]), ("stale", 3))
            self.job("apply", policy2)
            receipt = json.loads(self.job("apply", policy1, "--json"))
            self.assertEqual(receipt["receipts"][0]["sequence"], 1)
            wait_for(lambda: json.loads(self.job("task", "new", "--json"))["state"] == "accepted", proc)
            self.assertFalse((self.root / "release").exists())
            self.assertEqual(json.loads(self.job("task", "retired", "--json"))["state"], "withdrawn")
            wait_for(lambda: json.loads(self.job("status", "--json"))["field"].get("confirmed_release", 0) >= 1, proc)
            policy3 = package(3, dict(withdraw_where=[dict(model_id="new")]))
            self.job("apply", policy3)
            field = json.loads(self.job("status", "--json"))["field"]
            self.assertEqual(field["awaiting_release"], 0)
            brief = self.job("status", "--brief")
            self.assertIn("NPU 卡组", brief)
            self.assertEqual(len(brief.splitlines()), 1)
            self.job("snapshot", "--stage", "early", "--output", final, ok=False)
            (self.root / "release").touch()
            wait_for(lambda: (self.root / "state/r4-decisions/chosen.json").exists() and
                     json.loads(self.job("task", "automatic", "--json"))["state"] == "accepted", proc)
            self.job("seal", "--output", final)
            stdout, stderr = proc.communicate(timeout=20)
            self.assertEqual(proc.returncode, 0, stdout + stderr)
        finally:
            (self.root / "release").touch()
            if proc.poll() is None:
                proc.terminate()
            proc.communicate(timeout=15)
        result = json.loads(gzip.decompress(final.read_bytes()))
        self.assertEqual({name: row["fields"]["observed"] for name, row in result["tasks"].items()},
                         {"old":1,"new":3,"automatic":3})
        self.assertEqual(result["tasks"]["old"]["program_revision"], 1)
        self.assertEqual(result["tasks"]["new"]["program_revision"], 3)
        self.assertEqual(result["members"]["new"]["priority"], 51)
        self.assertEqual(result["members"]["new"]["control"], "withdrawn")
        self.assertEqual(result["members"]["automatic"]["priority"], 51)
        self.assertEqual(result["decisions"]["chosen.json"]["selected"], "automatic")
        second = json.loads(self.job("import", final, early, "--output", ledger, "--json", root=offline))
        self.assertEqual((second["new_files"], second["new_tasks"]), (1, 3))
        previous = ledger.read_bytes()
        self.assertEqual(json.loads(self.job("import", final, "--output", ledger, "--json",
                                             root=offline))["new_files"], 0)
        self.assertEqual(previous, ledger.read_bytes())

        def forged(name, value):
            value.pop("sha256")
            fingerprint = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
            value["sha256"] = hashlib.sha256(fingerprint.encode()).hexdigest()
            dest = self.tmp / name
            dest.write_text(json.dumps(value))
            self.job("import", dest, "--output", ledger, root=offline, ok=False)
            self.assertEqual(previous, ledger.read_bytes())

        inconsistent = json.loads(gzip.decompress(final.read_bytes()))
        inconsistent["tasks"]["new"]["generation"] += 1
        forged("late-generation.json", inconsistent)
        conflict = json.loads(gzip.decompress(final.read_bytes()))
        conflict["tasks"]["new"]["fields"]["observed"] = 4
        forged("conflict.json", conflict)
        missing = json.loads(gzip.decompress(final.read_bytes()))
        del missing["tasks"]["automatic"]
        forged("missing.json", missing)
        self.assertIn("清单", self.job("status", "--brief"))

    def test_coordinator_restart_shared_probe_and_worker_recovery(self):
        self.raw["rolling"] = True
        self.raw["io_slots"] = 1
        self.env["RUNQ_AUTHORITY_HOME"] = str(self.tmp / "local-identity")
        self.env["RUNQ_DISABLE_NPU"] = "1"
        app = self.app / "score.py"
        app.write_text(app.read_text().replace("metrics.save()", """
if env["RUNQ_GENERATION"] == "1":
    write(area/"ready-to-interrupt.json", {"ok": True})
    while not (Path(env["TIDE_SITE_ROOT"])/"interrupt").exists():
        time.sleep(.05)
    os._exit(22)
assert start == 2
metrics.save()"""))
        self.pack(1, coordinated=True)
        self.install(1)
        self.assertIn("COORDINATOR", self.job("run", "--cpu-only", ok=False))
        def launch(*args):
            proc = subprocess.Popen([PY, self.root / "job.py", *args], env=self.env,
                                    stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            def stop():
                if proc.poll() is None:
                    proc.terminate()
                proc.communicate(timeout=10)
            self.addCleanup(stop)
            return proc
        def wait(path, proc):
            until = time.monotonic() + 55
            while not list(self.root.glob(path)):
                if proc.poll() is not None:
                    self.fail(str(proc.communicate()))
                if time.monotonic() > until:
                    self.fail("timed out: " + path)
                time.sleep(.1)
        coordinator = launch("coordinator")
        wait("state/authority/status.json", coordinator)
        self.assertIn("already running", self.job("coordinator", ok=False))
        peers = [launch("check-share", "--round", "test", "--wait", "35", "--json") for _ in range(2)]
        for peer in peers:
            out, err = peer.communicate(timeout=45)
            self.assertEqual(peer.returncode, 0, out + err)
            result = json.loads(out)
            self.assertEqual((result["status"], result["recovered_step"], result["accepted_generation"]),
                             ("SAME_HOST", 1, 2))
        workers = [launch("run", "--cpu-only", "--idle-seconds", "20") for _ in range(2)]
        wait("state/attempts/*/1/ready-to-interrupt.json", workers[0])
        coordinator.kill()
        coordinator.communicate(timeout=5)
        (self.root / "interrupt").touch()
        coordinator = launch("coordinator")
        for worker in workers:
            out, err = worker.communicate(timeout=65)
            self.assertEqual(worker.returncode, 0, out + err)
        row = json.loads(self.job("task", "score", "--json"))
        self.assertEqual((row["state"], row["generation"]), ("accepted", 2))
        snap = self.tmp / "final.json"
        self.job("seal", "--output", snap)
        self.assertEqual(json.loads(snap.read_bytes())["tasks"]["score"]["fields"]["tokens"], 4)

    def test_operator_defers_running_rank_and_resumes_its_checkpoint(self):
        self.exercise_deferral(coordinated=False)

    def test_mount_operator_defers_running_rank_and_resumes_its_checkpoint(self):
        self.exercise_deferral(coordinated=True)

    def exercise_deferral(self, *, coordinated):
        self.raw["rolling"] = True
        t = self.raw["tasks"][0]
        t.update(allow_yield=True)
        t["metadata"] = dict(result_fields=["from_checkpoint"],result_equals={"from_checkpoint":True})
        (self.app / "score.py").write_text(
            'import os,json,subprocess,time\nfrom pathlib import Path\nenv=os.environ\n'
            'if env["RUNQ_GENERATION"]=="1":\n'
            '    assert env["TIDE_SITE_ALLOW_YIELD"]=="1" and env["RUNQ_BORROWED"]=="0"\n'
            '    while not Path(env["RUNQ_YIELD_REQUEST"]).exists(): time.sleep(.05)\n'
            '    path=Path(env["RUNQ_ATTEMPT_DIR"])/"state.bin";path.write_bytes(b"payload")\n'
            '    result=subprocess.check_output([env["RUNQ_CLI"],"--json","checkpoint",str(path),"--step","1","--yield"])\n'
            '    assert json.loads(result)["yielded"]\n'
            'else:\n'
            '    Path(env["TIDE_SITE_RESULT"]).write_text(json.dumps({"from_checkpoint":Path(env["RUNQ_RESUME_MANIFEST"]).is_file()}))\n')
        self.pack(1, coordinated=coordinated)
        self.install(1)
        if coordinated:
            self.env["RUNQ_AUTHORITY_HOME"] = str(self.tmp / "private-authority")
            manager = subprocess.Popen([PY, self.root / "job.py", "coordinator"], env=self.env,
                                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            def stop_manager():
                manager.terminate()
                manager.communicate(timeout=10)
            self.addCleanup(stop_manager)
            until = time.monotonic() + 30
            while not (self.root / "state/authority/status.json").exists():
                if manager.poll() is not None or time.monotonic() > until:
                    self.fail("mount coordinator did not start")
                time.sleep(.1)
        change = self.tmp / "change.json"
        actions = ["defer","resume"]
        for n, action in enumerate(actions, 1):
            change.write_text(json.dumps({action:["score"]}))
            args = ["--previous-policy",self.out/"site-policy-001.json"] if n == 2 else []
            self.call(PY,PACK,"--policy",change,"--compatible-with",self.out/"site-update-001.pyz","--output",self.out,*args)
        proc = subprocess.Popen([PY, self.root/"job.py", "--cpu-only","--idle-seconds","5"],
                                env=self.env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        try:
            def wait(check):
                until = time.monotonic() + 30
                while not check():
                    if proc.poll() is not None or time.monotonic() >= until:
                        self.fail("participant stopped or timed out")
                    time.sleep(.1)
            wait(lambda: bool(list((self.root/"state/attempts").glob("*/1/application-r0.json"))))
            self.job("apply",self.out/"site-policy-001.json")
            wait(lambda: bool(list((self.root/"state/attempts").glob("*/1/released-0.json"))) and
                 json.loads(self.job("task","score","--json"))["state"]=="deferred")
            self.job("apply",self.out/"site-policy-002.json")
            wait(lambda: json.loads(self.job("task","score","--json"))["state"]=="accepted")
            final=self.tmp/"done.json"
            self.job("seal","--output",final)
            stdout, stderr=proc.communicate(timeout=20)
            self.assertEqual(proc.returncode,0,stdout+stderr)
            row=json.loads(final.read_bytes())["tasks"]["score"]
            self.assertEqual((row["generation"],row["fields"]), (2,{"from_checkpoint": True}))
        finally:
            if proc.poll() is None:
                proc.terminate()
            proc.communicate(timeout=10)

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
