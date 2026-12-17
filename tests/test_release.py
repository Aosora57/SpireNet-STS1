"""Offline checks for the public checkpoint and training interfaces."""

from pathlib import Path
from unittest.mock import patch
import hashlib
import io
import tempfile
import unittest

from scripts.continue_run import recipe
from scripts.fetch_file import retrieve
from scripts.verify_results import verify, ROOT


class TestRelease(unittest.TestCase):
    def test_results(self):
        folders = [p.parent for p in (ROOT / "benchmarks").glob("*/evaluation.json")]
        self.assertTrue(folders)
        for folder in folders:
            verify(folder)

    def test_hash_checked_before_install(self):
        sha = hashlib.sha256(b"payload").hexdigest()
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "checkpoint.pt"
            url = "https://example.invalid/asset"
            with (
                patch("scripts.fetch_file.shutil.which", return_value=None),
                patch("scripts.fetch_file.time.sleep"),
                patch(
                    "scripts.fetch_file.urllib.request.urlopen",
                    side_effect=[OSError(), io.BytesIO(b"payload")],
                ) as fetch,
            ):
                retrieve(url, path, sha, 7)
                self.assertEqual(path.read_bytes(), b"payload")
                self.assertEqual(fetch.call_count, 2)
                retrieve(url, path, sha, 7)
                self.assertEqual(fetch.call_count, 2)
                with self.assertRaises(ValueError):
                    retrieve(url, path, "0" * 64)
                self.assertEqual(path.read_bytes(), b"payload")

    def test_recipe(self):
        self.assertIn("cpu", recipe([], "e"))
        self.assertIn("--compact-step", recipe([0], "e"))
        for k in "ehijklmn":
            args = recipe([0, 1], k)
            self.assertIn("--async-pair", args)
            self.assertIn("--bf16-residual", args)
            self.assertEqual("--assist-actor" in args, k in "jkln")
            self.assertEqual("--bucket-step" in args, k != "e")
            if k in "jkln":
                self.assertEqual(
                    args[args.index("--shard-percent") + 1], dict(j="25", k="40", l="35", n="25")[k]
                )
            size = 512 if k in "mn" else 384 if k in "il" else 256
            self.assertEqual(int(args[args.index("--micro") + 1]), size)
