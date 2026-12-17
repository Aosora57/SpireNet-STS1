"""Matched draws on the real native environment validate the buffered S36 path."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import torch

from spire1.train import Actor
from spire1.course import Course
from spire1.model import Spire1
from spire1.rollout import sample_cdf, decide
from spire1.async_pair import classify, TIGHT


class TestRollout(unittest.TestCase):
    def test_categorical(self):
        torch.manual_seed(129)
        p = torch.tensor([[0.0, 0.3, 0.0, 0.7, 0.0]]).repeat(100000, 1)
        u = torch.rand(len(p))
        u[:3] = torch.tensor([0.0, 0.3, 1.0 - 2**-24])
        a, log = sample_cdf(p, u)
        self.assertEqual(a[:3].tolist(), [1, 3, 3])
        self.assertLess(abs(float((a == 1).float().mean()) - 0.3), 0.006)
        self.assertTrue(torch.isfinite(log).all())
        torch.testing.assert_close(log.exp(), p.gather(1, a[:, None]).flatten())

    def test_matched_rollout(self):
        torch.set_num_threads(2)
        torch.manual_seed(117)
        model = Spire1("tiny").eval()
        args = SimpleNamespace(
            hero="ironclad",
            threads=2,
            envs=16,
            horizon=27,
            seed=431,
            cap=12,
            s49=False,
            s36=True,
            bf16=False,
            fast_rollout=False,
            tight_step=True,
        )
        ref = Actor(args, 7, Course())
        alt = Actor(args, 7, Course())

        def draw(p, n, *, generator):
            return sample_cdf(p, torch.rand(len(p), generator=generator))[0][:, None]

        for ver in (7, 8):
            args.fast_rollout = False
            with patch("torch.multinomial", side_effect=draw):
                expect, eps, _ = ref.collect(model, ver)
            args.fast_rollout = True
            d, got, _ = alt.collect(model, ver)
            self.assertEqual(got, eps)
            self.assertTrue(d["cut"].any())
            np.testing.assert_array_equal(d["_tiers"], classify(d["obs"], d["legal"], TIGHT))
            for k in expect:
                torch.testing.assert_close(d[k], expect[k], rtol=0, atol=0, msg=k)
            self.assertTrue(torch.equal(ref.rng.get_state(), alt.rng.get_state()))

    def test_decision(self):
        torch.set_num_threads(2)
        m = Spire1("4m-ref").eval()
        args = SimpleNamespace(hero="ironclad", envs=12, seed=431, cap=128, s49=False)
        env = Actor(args, 0, Course()).env
        x = torch.from_numpy(env.obs)
        mask = torch.from_numpy(env.mask).bool()
        u = torch.rand(len(x))
        with torch.no_grad():
            a = decide(m, x, mask, u, None)
            b = decide(m, x, mask, u, (72, 32))
            z = m(x, mask)
        torch.testing.assert_close(a, b, atol=2e-5, rtol=1e-4)
        torch.testing.assert_close(a[:, 2], z["value"])
