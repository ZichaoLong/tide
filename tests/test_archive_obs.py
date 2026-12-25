"""Local exercises for the three Bucketport archive callers."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from scripts.archive_obs import download, location
from scripts.r3_efs.assets import Objects, PREFIX
from scripts.restore_modelarts_archive import fetch


class ArchiveOBS(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.payload = b"frozen object"
        self.digest = hashlib.sha256(self.payload).hexdigest()

    def test_explicit_alias_and_physical_uri(self):
        self.assertEqual(location("east:/a b"), ("east", "a b"))
        self.assertEqual(location("east:a"), ("east", "a"))
        for ref in ("east:/../x", "east://abs", "east:/./x", "system:/x", "-flag:/x", "obs:/file"):
            with self.assertRaises(ValueError):
                location(ref)
        profiles = {"mine": {"bucket": "box", "prefix": "data/"}}
        with patch("subprocess.check_output", return_value=json.dumps(profiles)) as listing:
            self.assertEqual(location("obs://box/data/key"), ("mine", "key"))
            listing.assert_called_once_with(["bucketport", "--json", "profile", "list"])
            for other in ("obs://box/data2/key", "obs://other/data/key", "obs://box/data/../key",
                          "obs://box/data/k?versionId=test", "obs://box/data/"):
                with self.assertRaises(ValueError):
                    location(other)
            profiles["other"] = {"bucket": "box", "prefix": ""}
            listing.return_value = json.dumps(profiles)
            with self.assertRaisesRegex(ValueError, "unique"):
                location("obs://box/data/key")

    def provide(self, argv, **kwargs):
        self.assertEqual(argv[:5], ["bucketport", "--profile", "east", "--json", "cp"])
        self.assertTrue(argv[6].startswith("local:/"))
        self.assertTrue(kwargs["check"])
        self.assertEqual(kwargs["stdin"], subprocess.DEVNULL)
        Path(argv[6][6:]).write_bytes(self.payload)

    def test_cached_lookup_and_handoff(self):
        with patch("subprocess.run", side_effect=self.provide) as cmd:
            ref = {"key": "archive/key", "sha256": self.digest}
            for _ in range(2):
                self.assertEqual(fetch(ref, self.root).read_bytes(), self.payload)
            self.assertEqual(cmd.call_count, 1)
            self.assertEqual(cmd.call_args.args[0][5], "obs:archive/key")
            files = Objects(self.root / "dir", self.root / "empty")
            files.add(self.digest, len(self.payload), "test")
            files.fetch()
            self.assertEqual(cmd.call_args.args[0][5], "obs:" + PREFIX + self.digest)
            self.assertEqual((files.directory / self.digest).read_bytes(), self.payload)

    def test_private_stage_no_clobber(self):
        dest = self.root / "new"
        with patch("subprocess.run", side_effect=self.provide):
            for expected, size in (("0"*64, None), (self.digest, 1)):
                with self.assertRaises(ValueError):
                    download("east:/item", dest, expected, size)
                self.assertFalse(os.path.lexists(dest))
            dest.write_bytes(b"keep")
            with self.assertRaises(FileExistsError):
                download("east:/item", dest, self.digest)
            self.assertEqual(dest.read_bytes(), b"keep")

        def failed(argv, **kwargs):
            self.provide(argv, **kwargs)
            raise subprocess.CalledProcessError(1, argv)

        with patch("subprocess.run", side_effect=failed):
            with self.assertRaises(subprocess.CalledProcessError):
                download("east:/item", self.root / "partial")
        self.assertEqual(list(self.root.iterdir()), [dest])
