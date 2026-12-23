import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import torch

import amd19
from spire1.env import make
from spire1.model import Spire1
from spire1.packed_save import write
from spire1.rollout import ACTOR_BUCKETS, RolloutGraphs, actor_order, bootstrap_value
from spire1.s49_async import AsyncKick, FINE_LAYOUTS, FINE_WIDTHS, fine_tags, partition, sizes


class Amd19Tests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.addCleanup(os.chdir, Path.cwd())
        self.root = Path(self.tmp.name)

    def test_checkpoint_generations(self):
        for i in range(3):
            write(self.root, "latest.pt", {"args": {"amd_solo": True}, "step": i})
        for name, i in (("latest", 2), ("previous", 1)):
            self.assertEqual(
                torch.load(self.root / (name + ".pt"), weights_only=True)["step"], i
            )

    def test_actor_order(self):
        n = np.array([65, 47, 129, 63, 90, 48, 41, 77])
        a = np.array([32, 16, 3, 31, 2, 12, 50, 81])
        self.assertEqual(actor_order(n, a).tolist(), [1, 5, 3, 0, 4, 6, 2, 7])

    def test_large_micro_preserves_samples(self):
        self.assertEqual(sizes(384, True), (384, 192, 128, 80, 32))
        widths = sizes(384, True, amd_large=True)
        self.assertEqual(widths, (384, 320, 224, 160, 32))
        rng = np.random.default_rng(19)
        for micro, n in ((384, 8192), (384, 4096), (768, 8192), (768, 4096)):
            widths = sizes(micro, True, amd_large=True)
            self.assertEqual(widths[0], micro)
            order = rng.permutation(n)
            tags = rng.integers(0, 5, n)
            tags[:3] = 5
            blocks, remote, tail = partition(order, tags, widths, 0)
            self.assertFalse(any(x.size for x in remote))
            for i, block in enumerate(blocks):
                self.assertTrue((tags[block] <= i).all())
            self.assertTrue(set(range(3)).issubset(tail))
            flat = np.concatenate([x.ravel() for x in blocks] + [tail])
            np.testing.assert_array_equal(np.sort(flat), np.arange(n))

    def test_fine_layout_assignment(self):
        n, a = np.meshgrid(np.arange(2, 242), np.arange(1, 147))
        n, a = n.ravel(), a.ravel()
        tags = fine_tags(n, a)
        for i, (length, width) in enumerate(FINE_LAYOUTS):
            np.testing.assert_array_equal(tags <= i, (n <= length) & (a <= width))
        rng = np.random.default_rng(19)
        tags = fine_tags(rng.integers(2, 100, 8192), rng.integers(1, 23, 8192))
        tags[:5] = len(FINE_LAYOUTS)
        left, right, tail = partition(rng.permutation(len(tags)), tags, FINE_WIDTHS, 0)
        self.assertFalse(any(x.size for x in right))
        for i, block in enumerate(left):
            self.assertTrue((tags[block] <= i).all())
        self.assertTrue(set(range(5)).issubset(tail))
        np.testing.assert_array_equal(
            np.sort(np.concatenate([g.ravel() for g in left] + [tail])), np.arange(8192)
        )
        with self.assertRaises(ValueError):
            fine_tags(n, a * 0)

    def test_trial_flags(self):
        options = SimpleNamespace(run="trial", micro=384, updates=4, allocator_mib=8192,
                                  bf16_bootstrap=True, bucket_actor=True, publish_after=0)
        for flag in amd19.TRIALS:
            setattr(options, flag, True)
        recipe = amd19.amd_recipe(options, "trial.pt")
        self.assertEqual(recipe[recipe.index("--publish-after") + 1], "0")
        for flag in amd19.TRIALS:
            self.assertIn("--" + flag.replace("_", "-"), recipe)
        self.assertIn("--kl-feedback", recipe)

    def test_actor_oversize_fallback(self):
        g = RolloutGraphs.__new__(RolloutGraphs)
        g.x, g.m, g.u = range(152), None, None
        g.layouts, g.compact, g.s49 = ACTOR_BUCKETS, True, True
        g.model = Mock()
        g.slow = 0
        with patch("spire1.rollout.grouped_decision") as fallback:
            for n, a in [(129, 1), (8, 81)]:
                g._replay(n, a, None)
                fallback.assert_called_with(g.model, g.x, g.m, g.u, None, True, 38)
            self.assertEqual(g.slow, 2)

    def test_bucket_round_trip(self):
        # Exercise the actual gather + scatter path on CPU, including one
        # outlier which must run untruncated. Emulate graph scratch reuse.
        g = RolloutGraphs.__new__(RolloutGraphs)
        g.bucket_actor = True
        x = torch.arange(304, dtype=torch.float32).view(-1, 1)
        mask = (x % 3 == 0)
        u = x[:, 0] / 305
        g.inputs = [torch.empty_like(v) for v in (x, mask, u)]
        g.order_host = torch.empty(304, dtype=torch.long)
        g.order_gpu = torch.empty_like(g.order_host)
        g.x, g.m, g.u = [torch.empty_like(v[:152]) for v in (x, mask, u)]
        g.host, g.restored, g.ordered = [torch.empty(304, 3) for _ in range(3)]
        scratch = torch.empty(152, 3)
        counts = np.arange(304) % 100 + 2
        options = np.arange(304) % 17 + 1
        counts[12], options[99] = 134, 82

        def replay(n, a, tokens):
            idx = g.x[:, 0].long().numpy()
            self.assertEqual((n, a), (counts[idx].max(), options[idx].max()))
            return scratch.copy_(torch.cat((g.x, g.m, g.u[:, None]), dim=1))

        g._replay = replay
        actual = g.draw(x, mask, u, counts, options)
        torch.testing.assert_close(actual, torch.cat((x, mask, u[:, None]), dim=1))

    def test_uncommitted_tail(self):
        path = self.root / "train.jsonl"
        good = (
            json.dumps({"update": 10, "steps": 10 * amd19.base.ROWS, "ema_steps": 18})
            + "\n"
        )
        tail = '{"update":11}\n{"upda'
        path.write_bytes((good + tail).encode())
        amd19.reconcile(self.root, 10, 18)
        self.assertEqual(path.read_bytes(), good.encode())
        self.assertEqual(next(self.root.glob("*.bin")).read_bytes(), tail.encode())
        with self.assertRaises(ValueError):
            amd19.reconcile(self.root, 10, 20)

    def test_offline_pause_and_duration(self):
        amd19.request_pause(self.root)
        self.assertTrue((self.root / "DRAIN").exists())
        with (
            patch.object(sys, "argv", ["amd19.py", "train"]),
            patch("sys.stderr"),
            self.assertRaises(SystemExit),
        ):
            amd19.main()

    def test_continuous_requires_explicit_flag(self):
        with (
            patch.object(sys, "argv", ["amd19.py", "train", "--continuous"]),
            patch.object(amd19.base, "ROOT", self.root),
            patch.object(amd19.base, "assets"),
            patch.object(amd19, "train") as launch,
            patch.dict("os.environ"),
        ):
            amd19.main()
        opts, _ = launch.call_args.args
        self.assertTrue(opts.continuous)
        self.assertIsNone(opts.updates)
        self.assertFalse(opts.bucket_actor)
        self.assertIsNone(opts.bf16_bootstrap)
        self.assertEqual(opts.micro, 128)
        self.assertEqual(opts.allocator_mib, 8192)

    def test_bucket_cli(self):
        argv = ["amd19.py", "train", "--updates", "4", "--micro", "192",
                "--bucket-actor", "--bf16-bootstrap"]
        with (
            patch.object(sys, "argv", argv),
            patch.object(amd19.base, "ROOT", self.root),
            patch.object(amd19.base, "assets"),
            patch.object(amd19, "train") as launch,
            patch.dict("os.environ"),
        ):
            amd19.main()
        opts, _ = launch.call_args.args
        self.assertTrue(opts.bucket_actor and opts.bf16_bootstrap)
        self.assertEqual((opts.micro, opts.updates), (192, 4))
        for cap in (4096, 6144, 8192, 10240):
            opts.allocator_mib = cap
            recipe = amd19.amd_recipe(opts, "fork.pt")
            for flag in ("--gpu-mib", "--learner-mib"):
                self.assertEqual(recipe[recipe.index(flag) + 1], str(cap))
            self.assertIn("--bucket-actor", recipe)
            self.assertIn("--bf16-bootstrap", recipe)
            self.assertIn("--kl-feedback", recipe)
            self.assertEqual(recipe[recipe.index("--batch") + 1], "8192")

    def test_acquire_requires_consumed_upload(self):
        host = {"obs": torch.zeros(12, 1761)}
        w = SimpleNamespace(
            args=SimpleNamespace(envs=4, horizon=3),
            host=host,
            next=host,
            pending=True,
            helper=None,
            upload=Mock(),
        )
        with self.assertRaises(RuntimeError):
            AsyncKick.acquire_obs(w)
        w.pending = None
        obs = AsyncKick.acquire_obs(w)
        w.upload.synchronize.assert_called_once()
        self.assertEqual(obs.data_ptr(), host["obs"].data_ptr())
        self.assertEqual(obs.shape, (3, 4, 1761))

    @torch.no_grad()
    def test_bootstrap_head_matches(self):
        torch.set_num_threads(2)
        net = Spire1("19m-ref").eval()
        env = make(4, 10, "ironclad")
        env.reset([12, 13, 14, 15])
        x = torch.from_numpy(env.obs)
        mask = torch.from_numpy(env.mask).bool()
        torch.testing.assert_close(
            bootstrap_value(net, x), net(x, mask)["value"], rtol=0, atol=0
        )
