"""S36 split minibatches must produce the original gradient before clipping."""

import copy
import unittest
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import torch

from spire1 import s36
from spire1.train import Actor
from spire1.course import Course
from spire1.model import Spire1
from spire1.parallel import partitions


class TestShards(unittest.TestCase):
    def test_rows_exactly_once(self):
        rng = np.random.default_rng(221)
        for n in (1, 17, 256, 4096, 8192):
            order = rng.permutation(n)
            for ratio in (0, 0.23, 0.997, 1):
                small = rng.random(n) < ratio
                for nworker in (1, 2):
                    pieces = partitions(order, small, 256, nworker)
                    seen = []
                    for blocks, tail in pieces:
                        self.assertEqual(blocks.shape[1], 256)
                        self.assertTrue(small[blocks].all())
                        seen.extend((blocks.flatten(), tail))
                    np.testing.assert_array_equal(np.sort(np.concatenate(seen)), np.arange(n))

    def test_global_normalization_and_gradient(self):
        torch.set_num_threads(2)
        torch.manual_seed(339)
        args = SimpleNamespace(
            hero="ironclad", threads=2, envs=8, horizon=7, bf16=False, seed=321, cap=6, s49=False, s36=True
        )
        net = Spire1("tiny")
        shard0, shard1 = copy.deepcopy(net), copy.deepcopy(net)
        sample, _, _ = Actor(args, 0, Course()).collect(net, 0)
        d = {k: sample[k] for k in s36.FIELDS}
        choices = s36.normalize(d)
        n = len(choices)
        denom = choices.sum().clamp_min(1)
        known, hp = [d[k].sum().clamp_min(1) for k in ("known", "resolved")]

        def compute(model, ids):
            part = {k: t[ids] for k, t in d.items()}
            z = model(part["obs"], part["legal"], (96, 40))
            return s36.backward(
                model, z, part, choices[ids].float() / denom, known, hp, n, args, False, 0, None
            )

        ids = torch.randperm(n)
        whole = compute(net, ids)
        split = compute(shard0, ids[:17]) + compute(shard1, ids[17:])
        torch.testing.assert_close(whole, split, rtol=1e-4, atol=2e-6)
        for ref, a, b in zip(net.parameters(), shard0.parameters(), shard1.parameters()):
            if ref.grad is None:
                self.assertIsNone(a.grad)
                self.assertIsNone(b.grad)
            else:
                torch.testing.assert_close(ref.grad, a.grad + b.grad, rtol=1e-4, atol=2e-6)

    def test_jobs(self):
        from scripts import gpu_pair

        left, right = dict(pids={21}), dict(pids={22})
        self.assertEqual(gpu_pair.pair_reason(left, dict(pids=set())), "idle")
        self.assertEqual(gpu_pair.pair_reason(left, left), "same-process")
        records = {21: (9, 20, 35), 22: (9, 20, 36), 20: (9, 1, 30)}
        args = {
            21: [b"python", b"train.py", b"--local-rank=0"],
            22: [b"python", b"train.py", b"--local-rank=1"],
            20: [b"python", b"torchrun", b"train.py"],
        }
        with (
            patch.object(gpu_pair, "_identity", side_effect=records.__getitem__),
            patch.object(gpu_pair, "_argv", side_effect=args.__getitem__),
        ):
            self.assertEqual(gpu_pair.pair_reason(left, right), "distributed-launcher")
            args[22].append(b"different-training")
            self.assertIsNone(gpu_pair.pair_reason(left, right))
            args[22].pop()
            args[20] = [b"python", b"scheduler_i.py"]
            self.assertIsNone(gpu_pair.pair_reason(left, right))
        with patch.object(gpu_pair, "_identity", side_effect=PermissionError()):
            self.assertIsNone(gpu_pair.pair_reason(left, right))

    def test_guard(self):
        # The SSH launcher uses POSIX locks, including when testing from Windows.
        import sys

        if sys.platform == "win32":
            self.skipTest("tested on the Linux training host")
        from scripts import gpu_job
        from scripts.course_status import remaining

        self.assertEqual(remaining(100_000_000, 13729, 100_000_000), "已达到")
        self.assertEqual(remaining(99_999_999, 13729, 100_000_000), "不足 1 分钟")
        self.assertEqual(remaining(100_000_000, 13729, 200_000_000), "还需约 2 小时 1 分钟")

        state = {str(k): dict(index=k, free=18000, load=45, pids={101}) for k in (4, 5, 6)}
        with patch.object(gpu_job, "status", return_value=state), patch.object(gpu_job.time, "sleep"):
            with self.assertRaises(ValueError):
                gpu_job.choose(3)
            with patch.dict(state["4"], pids={102}), patch("scripts.gpu_pair._role", return_value=None):
                self.assertEqual(list(gpu_job.choose(2)), ["5", "6"])
                with self.assertRaises(SystemExit):
                    gpu_job.choose(2, fixed=(4, 5))
            with patch.dict(state["6"], pids=set()):
                self.assertEqual(list(gpu_job.choose(2)), ["6", "4"])
            for key, value in (("load", 75), ("free", 14999), ("pids", {6, 7})):
                with patch.dict(state["6"], {key: value}):
                    with self.assertRaises(SystemExit) as stopped:
                        gpu_job.choose(2, fixed=(4, 6))
                    self.assertEqual(stopped.exception.code, 75)
                    self.assertEqual(len(gpu_job.choose(2)), 2)
            with self.assertRaises(SystemExit):
                gpu_job.choose(2, exclude=("4", "5"))
            with self.assertRaises(SystemExit):
                gpu_job.choose(1, fixed=(0,))
