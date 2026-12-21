import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import training19 as t


class Training19Tests(unittest.TestCase):
    def test_recipe(self):
        args = t.recipe("tmp", t.ASSETS[0], 128, None)
        self.assertIn("--continuous", args)
        self.assertIn("--kl-feedback", args)
        self.assertIn("--s49-solo", args)
        self.assertNotIn("--assist-actor", args)
        for key, value in (("--actor-gpu", "0"), ("--shard-percent", "0"), ("--envs", "304"),
                           ("--horizon", "256"), ("--lr", "2.25e-5"), ("--micro", "128")):
            self.assertEqual(args[args.index(key)+1], value)
        self.assertEqual(t.recipe("tmp", Path("latest.pt"), 96, 2)[-2:], ["--updates", "2"])
        self.assertEqual(t.ROWS * t.META["step"], t.META["samples"])

    def test_release(self):
        score = dict(cuts=0, wins=437)
        self.assertFalse(t.eligible([score] * 2))
        self.assertTrue(t.eligible([score] * 3))
        for fail in (dict(score, cuts=6), dict(score, wins=436)):
            self.assertFalse(t.eligible([score, score, fail]))

    def test_device(self):
        with patch("training19.subprocess.check_output", return_value="2, GPU-a, 8000, 51\n"):
            self.assertEqual(t.gpu_info(2), ("GPU-a", 8000, 51))
            with self.assertRaises(RuntimeError):
                t.gpu_info(1)

    def test_production_arguments_reach_device_check_without_cuda(self):
        from spire1 import train, devices
        argv = ["train", *t.recipe("check19", t.ASSETS[0], 128, None)]
        with (patch.object(sys, "argv", argv),
              patch.object(devices, "ALLOWED", (2,)),
              patch.object(devices, "verify_training_visibility", side_effect=RuntimeError("preflight")) as guard,
              self.assertRaisesRegex(RuntimeError, "preflight")):
            train.main()
        guard.assert_called_once_with(1)
