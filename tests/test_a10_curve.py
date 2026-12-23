"""The 10M curve is opt-in, based on environment samples and independent of pause times."""
import json
from contextlib import chdir
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch
from tempfile import TemporaryDirectory

import amd19
from spire1.train import snapshot_paths
from scripts import a10_curve as curve


class A10CurveTests(TestCase):
    def test_plan_and_resume(self):
        rows = amd19.base.ROWS
        plan = list(curve.schedule(670_064_640, 1_000_000_000, 3702.4))
        self.assertEqual(len(plan), 33)
        self.assertEqual((plan[0]["actual"], plan[-1]["actual"]), (680_026_112, 1_000_038_400))
        self.assertEqual(amd19.updates_until(8610, 1_000_000_000), 4240)
        self.assertEqual(amd19.updates_until(8610 + 385, 1_000_000_000), 3855)
        self.assertEqual(amd19.updates_until(8610, 8612 * rows), 2)
        with self.assertRaises(ValueError):
            amd19.updates_until(12850, 1_000_000_000)
        # Include pauses before, exactly on and immediately after boundaries.
        paths = []
        for first, last in [(8611, 8737), (8738, 8738), (8739, 8995), (8996, 12850)]:
            for n in range(first, last+1):
                paths.extend(snapshot_paths(Path("."), None, n*rows, rows, milestone=False, curve=True))
        self.assertEqual([x.name for x in paths], [f"curve-{p['target']:010d}.pt" for p in plan])
        for p in plan:
            self.assertTrue(p["actual"] - rows < p["target"] <= p["actual"])

    def test_same_update(self):
        d = Path("checkpoints")
        paths = snapshot_paths(d, 67, 700026880, 77824, milestone=True, curve=True)
        self.assertEqual([p.name for p in paths], ["panel-000067.pt", "milestone-000007.pt",
                                                  "curve-0700000000.pt"])
        self.assertEqual(snapshot_paths(d, 67, 700026880, 77824, milestone=True, curve=False),
                         paths[:2])
        self.assertEqual(snapshot_paths(d, None, 680026112, 77824, milestone=True, curve=False), [])

    def test_cli(self):
        with TemporaryDirectory() as tmp, chdir(tmp), patch.dict("os.environ"):
            with (patch.object(amd19.base, "ROOT", Path(tmp)),
                  patch.object(amd19.base, "assets"), patch.object(amd19, "train") as start,
                  patch("sys.argv", ["amd19.py", "train", "--target-steps", "1000000000",
                                     "--a10-curve", "--micro", "384", "--fine-buckets"])):
                amd19.main()
                opts, _ = start.call_args.args
                self.assertEqual(opts.target_steps, 1_000_000_000)
                opts.updates = amd19.updates_until(8610, opts.target_steps)
                args = amd19.amd_recipe(opts, "copy.pt")
                self.assertIn("--a10-curve", args)
                self.assertEqual(args[args.index("--updates")+1], "4240")
                self.assertNotIn("--continuous", args)

    def test_seed_pairing(self):
        row = {}
        curve.add_paired(row, [1, 1, 0, 1, 0], [0, 0, 1, 1, 0])
        self.assertEqual((row["new_wins"], row["lost_wins"], row["change_pp"]), (2, 1, 20.0))
        self.assertEqual(row["mcnemar_p"], 1.0)
        self.assertEqual(curve.wilson(380, 512), (70.259, 77.818))

    def test_kick_override_only(self):
        recipes = []
        with TemporaryDirectory() as tmp, chdir(tmp), patch.dict("os.environ"):
            for value in (None, "1.5", "0.75"):
                argv = ["amd19.py", "train", "--target-steps", "860000000",
                        "--pause-at-target", "--a10-curve", "--micro", "384"]
                if value:
                    argv.extend(["--kick-pi", value])
                with (patch.object(amd19.base, "ROOT", Path(tmp)),
                      patch.object(amd19.base, "assets"), patch.object(amd19, "train") as start,
                      patch("sys.argv", argv)):
                    amd19.main()
                    opts, _ = start.call_args.args
                    self.assertTrue(opts.pause_at_target)
                    opts.updates = amd19.updates_until(10657, opts.target_steps)
                    self.assertEqual(opts.updates, 394)
                    recipes.append(amd19.amd_recipe(opts, "same.pt"))
        default, a, b = recipes
        self.assertEqual(default, a)
        self.assertEqual(a[a.index("--kick-pi")+1], "1.5")
        self.assertEqual(b[b.index("--kick-pi")+1], "0.75")
        self.assertEqual(b[b.index("--kick-v")+1], "0.5")
        self.assertEqual(sum(x != y for x, y in zip(a, b, strict=True)), 1)

    def test_bad_panel(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            model = {"samples": 10, "n": 512, "sha256": "good"}
            info = dict(models={"m": model}, engine="s", asc=10, hero="ironclad", mode="greedy",
                        final_act=False, cap=4096, start=62000000)
            (folder/"summary.json").write_text(json.dumps(info))
            with self.assertRaisesRegex(ValueError, "Incompatible"):
                curve.panel(folder, "bad", 10, "s")
            (folder/"m.jsonl").write_text('{"seed": 62000001}\n')
            with self.assertRaisesRegex(ValueError, "Seed"):
                curve.panel(folder, "good", 10, "s")

    def test_cpu_only(self):
        with TemporaryDirectory() as tmp, patch.object(curve.subprocess, "run") as invoke:
            curve.evaluate(Path(tmp)/"ema.pt", Path(tmp)/"output")
            args = invoke.call_args.args[0]
            self.assertIn("--greedy", args)
            for opt, value in {"--device":"cpu", "--n":"512", "--batch":"128",
                               "--threads":"4", "--asc":"10", "--panel":"course"}.items():
                self.assertEqual(args[args.index(opt)+1], value)
            self.assertEqual(args[args.index("-m")+1], "spire1.evaluate")
