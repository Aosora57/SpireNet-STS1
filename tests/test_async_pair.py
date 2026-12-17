"""Exact minibatch coverage and numerical equivalence of the two-device data path."""

import copy
import sys
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from spire1.async_pair import classify, schedule, flat_parameters, SHORT, WIDE
from spire1.model import Spire1
from spire1.train import Actor
from spire1.course import Course
from spire1 import s36


class TestAsyncPair(unittest.TestCase):
    @unittest.skipIf(sys.platform == "win32", "Linux scheduler uses POSIX locks")
    def test_limits(self):
        from scripts.course_train import graph_flags

        self.assertIn("--async-pair", graph_flags(2, False, True, True))
        for args in (
            (1, False, True, True),
            (2, True, True, True),
            (2, False, False, True),
            (2, False, True, False),
        ):
            self.assertNotIn("--async-pair", graph_flags(*args))
        self.assertEqual(graph_flags(2, False, True, False), ["--graphs", "--graph-step"])
        base = ["--graphs", "--graph-step"]
        self.assertEqual(graph_flags(1, False, True, True, "original"), base)
        self.assertEqual(graph_flags(1, False, True, True, "compact"), base + ["--compact-step"])
        self.assertEqual(
            graph_flags(1, False, True, True, "residual"), base + ["--compact-step", "--bf16-residual"]
        )
        self.assertEqual(graph_flags(1, True, True, True, "residual"), ["--graphs"])
        self.assertEqual(graph_flags(1, False, False, True, "residual"), [])
        self.assertEqual(graph_flags(2, False, True, True, "residual"), base + ["--async-pair"])
        self.assertEqual(
            graph_flags(2, False, True, True, "residual", True),
            base + ["--async-pair", "--bf16-residual", "--fast-rollout", "--packed-save"],
        )
        self.assertEqual(
            graph_flags(1, False, True, True, "residual", True),
            base + ["--compact-step", "--bf16-residual"],
        )
        self.assertEqual(graph_flags(2, True, True, True, "original", True), ["--graphs"])
        self.assertEqual(graph_flags(2, False, True, False, "original", True), base)

    def test_full_coverage(self):
        rng = np.random.default_rng(1234)
        for n in (1, 127, 128, 255, 256, 8192, 4096):
            order = rng.permutation(n)
            for probs in ((1, 0, 0), (0, 1, 0), (0, 0, 1), (0.877, 0.12, 0.003)):
                tiers = rng.choice(3, n, p=probs)
                s, w, r = schedule(order, tiers, 256, 128)
                self.assertTrue((tiers[s] == 0).all())
                self.assertTrue((tiers[w] <= 1).all())
                np.testing.assert_array_equal(
                    np.sort(np.concatenate([s.ravel(), w.ravel(), r])), np.arange(n)
                )

    def test_bounds(self):
        x = torch.zeros(5, 1761)
        legal = torch.zeros(5, 160, dtype=torch.bool)
        legal[:, 0] = True
        legal[2, : SHORT[1] + 1] = True
        legal[3, : WIDE[1] + 1] = True
        x[1, 706 : 706 + 2 * (SHORT[0] - 1) : 2] = 1
        x[4, 706:898:2] = 1
        self.assertEqual(classify(x, legal).tolist(), [0, 1, 1, 2, 2])
        legal[0] = False
        with self.assertRaises(ValueError):
            classify(x, legal)

    def test_snapshot_and_loss(self):
        torch.set_num_threads(2)
        torch.manual_seed(76)
        net = Spire1("tiny")
        args = SimpleNamespace(
            hero="ironclad", threads=2, envs=8, horizon=9, bf16=False, seed=431, cap=8, s49=False, s36=True
        )
        actor = Actor(args, 0, Course())
        sample, _, _ = actor.collect(net, 0)
        ema = copy.deepcopy(net).requires_grad_(False).eval()
        acting = copy.deepcopy(ema)
        source, target = flat_parameters(ema), flat_parameters(acting)
        self.assertNotEqual(source.data_ptr(), target.data_ptr())
        next(ema.parameters()).add_(0.01)
        self.assertFalse(torch.equal(source, target))
        target.copy_(source)
        for p, q in zip(ema.parameters(), acting.parameters()):
            self.assertTrue(torch.equal(p, q))
        d = {k: sample[k] for k in s36.FIELDS}
        tiers = classify(d["obs"], d["legal"])
        choices = s36.normalize(d)
        n = len(choices)
        denom = choices.sum().clamp_min(1)
        total = [d[k].sum().clamp_min(1) for k in ("known", "resolved")]
        ref = copy.deepcopy(net)

        def compute(model, ids, layout):
            z = {k: v[ids] for k, v in d.items()}
            out = model(z["obs"], z["legal"], layout)
            return s36.backward(
                model, out, z, choices[ids].float() / denom, *total, n, args, False, 0, None
            )

        order = np.random.default_rng(3).permutation(n)
        truth = compute(ref, order, None)
        tiers[order[1:15]] = np.maximum(1, tiers[order[1:15]])
        tiers[order[0]] = 2
        blocks, big, tail = schedule(order, tiers, 8, 4)
        self.assertGreater(min(len(blocks), len(big), len(tail)), 0)
        scores = sum(compute(net, idx, SHORT) for idx in blocks)
        scores += sum(compute(net, idx, WIDE) for idx in big)
        scores += compute(net, tail, None)
        torch.testing.assert_close(scores, truth, rtol=2e-4, atol=4e-6)
        for p, q in zip(ref.parameters(), net.parameters()):
            torch.testing.assert_close(p.grad, q.grad, rtol=2e-4, atol=5e-6)
