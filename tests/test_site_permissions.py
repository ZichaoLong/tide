import json
import os
from pathlib import Path
import stat
import subprocess
import sys
import tempfile
import unittest


TOOL = Path(__file__).resolve().parents[1] / "scripts/tide-perms.py"


class SharedPermissions(unittest.TestCase):
    def setUp(self):
        area = tempfile.TemporaryDirectory()
        self.addCleanup(area.cleanup)
        tmp = Path(area.name)
        self.root, self.state, self.attempts = tmp / "site", tmp / "state", tmp / "weights"
        self.release = self.root / "programs" / ("a" * 64)
        self.release.mkdir(parents=True)
        (self.release / "runq").mkdir()
        self.launcher = self.release / "runq/runq"
        self.launcher.touch(mode=0o600)
        (self.root / "job.py").touch()
        (self.root / "base").mkdir()
        (self.root / "current").symlink_to(self.release.relative_to(self.root))
        self.state.mkdir()
        self.attempts.mkdir()
        (self.state / "attempts").symlink_to(self.attempts)
        self.weight = self.attempts / "task" / "1" / "shard"
        self.weight.parent.mkdir(parents=True)
        self.weight.write_bytes(b"checkpoint")
        for path, obj in ((self.root / "locations.json", dict(site="field", state="../state", attempts="../weights")),
                          (self.release / "identity.json", dict(batch="batch", base="hash")),
                          (self.state / "site.json", dict(batch="batch", base="hash", site="field"))):
            path.write_text(json.dumps(obj))
            path.chmod(0o600)
        self.weight.chmod(0o600)
        self.state.chmod(0o1777)
        self.unrelated = tmp / "other-project"
        self.unrelated.write_text("outside")
        self.unrelated.chmod(0o600)
        (self.state / "link").symlink_to(self.unrelated)
        os.mkfifo(self.state / "pipe", 0o600)

    def call(self, *args, rc=0, gid=None):
        gid = os.getegid() if gid is None else gid
        policy = [] if "--public" in args else ["--gid", str(gid)]
        proc = subprocess.run([sys.executable, "-B", TOOL, "--root", self.root, *policy, *args],
                              text=True, capture_output=True, timeout=10)
        self.assertEqual(proc.returncode, rc, (proc.stdout, proc.stderr))
        return proc.stdout + proc.stderr

    def test_public_workspace_without_a_common_group(self):
        previous = self.weight.stat().st_gid
        self.call("--public", "--apply")
        self.call("--public", "--check")
        self.assertEqual(self.state.stat().st_mode & 0o1777, 0o777)
        self.assertEqual(self.attempts.stat().st_mode & 0o777, 0o777)
        self.assertEqual(self.weight.stat().st_mode & 0o666, 0o666)
        self.assertEqual(self.weight.stat().st_gid, previous)
        self.assertEqual(self.launcher.stat().st_mode & 0o555, 0o555)
        self.assertEqual(self.unrelated.stat().st_mode & 0o777, 0o600)

    def test_existing_tree_and_live_writes(self):
        mode = lambda p: stat.S_IMODE(p.stat().st_mode)
        self.assertIn(str(self.attempts), self.call())
        self.call("--check", rc=1)
        self.assertEqual(mode(self.state), 0o1777)
        self.call("--part", "control", "--apply")
        self.assertEqual(mode(self.state), 0o2777)
        self.assertEqual(mode(self.weight), 0o600)
        self.assertEqual(mode(self.state / "site.json"), 0o660)
        self.assertEqual(mode(self.launcher) & 0o550, 0o550)
        self.assertEqual(mode(self.unrelated), 0o600)
        self.assertEqual(mode(self.state / "pipe"), 0o600)
        self.call("--apply", "--part", "checkpoints")
        self.assertEqual(mode(self.weight), 0o660)
        self.assertEqual(self.weight.read_bytes(), b"checkpoint")
        self.assertIn("发现差异=0", self.call("--check"))
        self.assertIn("已修=0", self.call("--apply"))

    def test_supplementary_group_inherited_after_repair(self):
        groups = [g for g in os.getgroups() if g != os.getegid()]
        if not groups:
            self.skipTest("requires a second local group")
        gid = groups[0]
        self.call("--apply", gid=gid)
        for path in (self.root, self.state, self.attempts, self.weight, self.launcher):
            self.assertEqual(path.stat().st_gid, gid)
        next_dir = self.attempts / "next"
        next_dir.mkdir()
        self.assertEqual(next_dir.stat().st_gid, gid)
        self.assertTrue(next_dir.stat().st_mode & stat.S_ISGID)

    def test_unrelated_or_overlapping_locations(self):
        (self.state / "site.json").write_text(json.dumps(dict(batch="other", base="hash", site="field")))
        self.assertIn("批次不符", self.call("--apply", rc=1))
        (self.state / "site.json").write_text(json.dumps(dict(batch="batch", base="hash", site="field")))
        locations = self.root / "locations.json"
        data = json.loads(locations.read_text())
        data["attempts"] = ".."
        locations.write_text(json.dumps(data))
        (self.state / "attempts").unlink()
        (self.state / "attempts").symlink_to(self.root.parent)
        self.assertIn("上层目录", self.call("--apply", rc=1))
        self.assertEqual(stat.S_IMODE(self.state.stat().st_mode), 0o1777)


if __name__ == "__main__":
    unittest.main()
