"""Public showcase, release selection, CLI boundaries and optional offline bridge."""

import argparse
import io
import json
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from scripts import demo_runtime, download, play, verify_results


class ShowcaseTest(unittest.TestCase):
    def test_asset_selection(self):
        releases = download.manifest()
        self.assertEqual(download.select(releases, "policy")[0], "3800085888")
        self.assertEqual(download.select(releases, "both")[0], "452535040")
        self.assertEqual(download.select(releases, "resume")[0], "452535040")
        self.assertEqual(download.select(releases, "policy", "4000093568")[0], "4000093568")
        with self.assertRaises(ValueError):
            download.select(releases, "both", "4000093568")

    def test_panels(self):
        panels = verify_results.verify_ironclad()
        old = panels["3800085888"]["traces10"]
        new = panels["4000093568"]["traces10"]
        self.assertEqual(sum(x[3] != y[3] for x, y in zip(old, new)), 79)
        with self.assertRaises(ValueError):
            verify_results.check_rows([old[0], old[0]], 62000000, 2)

    def test_never_load_bad_file_or_fetch_implicitly(self):
        steps, release = download.select(download.manifest(), "policy")
        with (
            tempfile.TemporaryDirectory() as folder,
            patch.object(play, "ROOT", Path(folder)),
            patch.object(play, "fetch") as fetch,
        ):
            with self.assertRaises(FileNotFoundError):
                play.verified_policy(steps, release)
            p = Path(folder) / "downloads" / release["assets"]["policy"]["file"]
            p.parent.mkdir()
            p.write_bytes(b"corrupt")
            with self.assertRaises(ValueError):
                play.verified_policy(steps, release, True)
            fetch.assert_not_called()

    def test_cli_default_is_local(self):
        with (
            patch.dict(play.os.environ),
            patch.object(play, "verified_policy", return_value="policy.pt") as file,
            patch.object(play, "simulate", return_value=0) as simulate,
            patch.object(play, "bridge") as bridge,
        ):
            self.assertEqual(play.main(["--json"]), 0)
            self.assertFalse(file.call_args.args[2])
            args = simulate.call_args.args[-1]
            self.assertEqual((args.seed, args.asc), (62000000, 10))
            bridge.assert_not_called()
        for seed in ("", "0", "-3", str(1 << 48), "abc"):
            with self.assertRaises(argparse.ArgumentTypeError):
                play.seed_value(seed)

    def test_menu_does_not_start_steam_by_default(self):
        with (
            redirect_stdout(io.StringIO()),
            patch("builtins.input", side_effect=["", "", "A21", "a17"]),
            patch.object(play, "main", return_value=0) as call,
        ):
            self.assertEqual(play.menu(), 0)
            self.assertEqual(
                call.call_args.args[0],
                ["--steps", "3800085888", "--asc", "17", "--seed", "random", "--download"],
            )

    def test_separate_chinese_profile(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            launch = SimpleNamespace(profile_dir=lambda name: root / name)
            prefs = Path("preferences/STSGameplaySettings")
            src = root / "unlocked" / prefs
            src.parent.mkdir(parents=True)
            src.write_text('{"LANGUAGE":"ENG","Fast Mode":"true"}', encoding="ascii")
            name = demo_runtime.prepare_profile(launch)
            self.assertEqual(demo_runtime.prepare_profile(launch), name)
            self.assertEqual(json.loads(src.read_bytes())["LANGUAGE"], "ENG")
            self.assertEqual(json.loads((root / name / prefs).read_bytes())["LANGUAGE"], "ZHS")
            (root / name / "info.displayconfig").write_text("bad", encoding="ascii")
            with self.assertRaises(RuntimeError):
                demo_runtime.prepare_profile(launch)

    def test_steam_summary(self):
        data = json.loads((play.ROOT / "benchmarks/ironclad/steam-a10.json").read_bytes())
        self.assertEqual((data["status"], data["differing_steps"], data["compared"]), ("exact", 0, 895))
        self.assertEqual([f["floor"] for f in data["floors"]], list(range(51)))
        self.assertEqual(sum(f["played"] for f in data["floors"]), data["cards_played"])

    @unittest.skipUnless(sys.platform == "win32", "Windows bridge")
    def test_bridge_without_game(self):
        for item in (
            "build/sts_replay.exe",
            "vendor/toolkit/verify/env_replay.py",
            "downloads/policy-3800085888.pt",
        ):
            if not (play.ROOT / item).exists():
                self.skipTest("Needs the optional Windows bridge and featured policy")
        result = subprocess.run(
            [sys.executable, "-X", "utf8", "scripts/play.py", "--protocol", "--seed", "277343935992060"],
            cwd=play.ROOT,
            check=True,
            timeout=180,
            capture_output=True,
            encoding="utf8",
        )
        self.assertIn("Offline protocol test", result.stdout)
        self.assertIn("actions 836 commands 894", result.stdout)
