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

from scripts import build_showcase, demo_runtime, download, play, verify_results


class ShowcaseTest(unittest.TestCase):
    def test_asset_selection(self):
        releases = download.manifest()
        self.assertEqual(download.select(releases, "policy")[0], "3800085888")
        self.assertEqual(download.select(releases, "both")[0], "452535040")
        self.assertEqual(download.select(releases, "resume")[0], "452535040")
        self.assertEqual(download.select(releases, "policy", "4000093568")[0], "4000093568")
        with self.assertRaises(ValueError):
            download.select(releases, "both", "4000093568")

    def test_english_menu_preserves_launch_arguments(self):
        with (
            patch("builtins.input", side_effect=("5", "4", "3", "A17", "2")),
            patch.object(play, "main", return_value=0) as run,
            redirect_stdout(io.StringIO()) as output,
        ):
            self.assertEqual(play.menu(), 0)
        self.assertIn("Watch in Steam", output.getvalue())
        run.assert_called_once_with([
            "--steps", "4000093568", "--asc", "17", "--seed", "random", "--download",
            "--lang", "en", "--watch", "--speed", "2",
        ])

    def test_setup_prompts_separate_game_from_simulation(self):
        prompts = build_showcase.read_prompts()
        self.assertEqual(set(prompts), {"zh", "en"})
        for lang, agent in (("zh", "AGENTS.zh-CN.md"), ("en", "AGENTS.md")):
            setup, steam = (prompts[lang][mode] for mode in ("setup", "steam"))
            for text in ("SpireNet-STS1/releases/latest", "SHA256SUMS.txt", "SpireNet-Windows-x64.zip",
                         agent, "setup-windows.cmd --no-pause", "bash setup-linux.sh",
                         "--asc 10 --seed 62000000 --json", "episode"):
                self.assertIn(text, setup)
            self.assertNotIn("--game", setup)
            self.assertNotIn("--watch", setup + steam)
            for text in ("ModTheSpire", "BaseMod", "--bridge --game --steamapps", "--protocol"):
                self.assertIn(text, steam)

    def test_keyboard_help_returns_to_menu_without_starting_anything(self):
        with (
            patch("builtins.input", side_effect=["6", "5", "6", "0"]),
            patch.object(play, "main") as start,
            patch.object(play.subprocess, "call") as process,
            redirect_stdout(io.StringIO()) as output,
        ):
            self.assertEqual(play.menu(), 0)
        start.assert_not_called()
        process.assert_not_called()
        for text in ("无需游戏", "AI 下一步", "F6", "F7", "ModTheSpire", "BaseMod", "card rewards"):
            self.assertIn(text, output.getvalue())

    @unittest.skipUnless(sys.platform == "win32", "Steam setup uses Windows")
    def test_missing_game_is_reported_before_bridge_downloads(self):
        if " " in str(play.ROOT) or " " in sys.executable:
            self.skipTest("Bridge paths with spaces are rejected before the library check")
        with tempfile.TemporaryDirectory() as folder:
            result = subprocess.run(
                [sys.executable, "-X", "utf8", "scripts/bootstrap.py", "--bridge", "--game",
                 "--steamapps", folder],
                cwd=play.ROOT, capture_output=True, encoding="utf8", timeout=15,
            )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("desktop-1.0.jar", result.stderr)
        self.assertNotIn("Fetching", result.stdout)
        self.assertNotIn("OK toolkit", result.stdout)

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

    def test_frame_pacing(self):
        root = play.ROOT
        compiler = root / "vendor/toolkit/vendor/dl/ecj-3.26.0.jar"
        java = root / "steam/sandbox/game/jre/bin/java.exe"
        if not (java.is_file() and compiler.is_file()):
            self.skipTest("Requires local JRE and ECJ")
        import hashlib

        self.assertEqual(hashlib.sha256(compiler.read_bytes()).hexdigest(), demo_runtime.ECJ_SHA)
        with tempfile.TemporaryDirectory() as temp:
            subprocess.run(
                [
                    java,
                    "-jar",
                    compiler,
                    "-8",
                    "-nowarn",
                    "-encoding",
                    "UTF-8",
                    "-d",
                    temp,
                    root / "scripts/demo/FramePacer.java",
                    root / "scripts/demo/Playback.java",
                    root / "tests/FramePacerTest.java",
                ],
                check=True,
                timeout=45,
            )
            subprocess.run([java, "-cp", temp, "spirenet.demo.FramePacerTest"], check=True, timeout=15)

    def test_pauses_preserve_remaining_reply_budget(self):
        with tempfile.TemporaryDirectory() as name, patch.object(demo_runtime.time, "monotonic") as clock:
            controls = demo_runtime.DemoControls(Path(name), 3)
            clock.return_value = 10
            remaining = controls.reply_deadline(60)
            controls.path.write_text("3 1 0 1", encoding="ascii")
            clock.return_value = 1200
            self.assertGreater(remaining(), 0)
            controls.path.write_text("1 2 1180000000000 2", encoding="ascii")
            self.assertEqual(remaining(), 50)
            controls.path.write_text("4 0 1180000000000 3", encoding="ascii")
            clock.return_value = 1251
            self.assertLess(remaining(), 0)

    def test_preview_and_step(self):
        with tempfile.TemporaryDirectory() as name:
            controls = demo_runtime.DemoControls(Path(name), 3)
            controls.path.write_text("1 1 0 23", encoding="ascii")
            state = {"game_state": {"choice_list": ["闪电霹雳", "燃烧契约"]}}
            waits = []

            def step(wait, where):
                waits.append(wait)
                controls.path.write_text("1 2 80000000 24", encoding="ascii")

            session = SimpleNamespace(_expect_quiet=step, game=SimpleNamespace(alive=lambda: True))
            with redirect_stdout(io.StringIO()):
                controls.before_send(session, state, "choose 1")
            self.assertEqual(len(waits), 1)
            self.assertEqual((Path(name) / "next.txt").read_text("utf8"), "23 选择第 2 项 燃烧契约")
            reward = {"game_state": {"screen_type": "COMBAT_REWARD", "choice_list": ["gold", "card"]}}
            self.assertEqual(demo_runtime.describe_command(reward, "choose 0"), "选择第 1 项 金币")
            state = {
                "game_state": {
                    "combat_state": {
                        "hand": [{"name": "痛击"}],
                        "monsters": [{"name": "虱虫"}, {"name": "史莱姆"}],
                    }
                }
            }
            self.assertEqual(
                demo_runtime.describe_command(state, "play 1 1"), "打出第 1 张 痛击 → 2 号 史莱姆"
            )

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
