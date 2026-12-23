"""CPU parity checks for frozen inference caches and S49 actor publication."""
import unittest

import torch

from spire1.amd_frozen import prepare, refresh, teacher_outputs
from spire1.async_pair import flat_parameters
from spire1.env import make
from spire1.model import Spire1
from spire1.precision import enable_bf16_residual


class FrozenTrials(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        env = make(4, 10, "ironclad")
        env.reset([9980, 9981, 9982, 9983])
        cls.x = torch.from_numpy(env.obs.copy())
        cls.m = torch.from_numpy(env.mask.copy()).bool()

    def _net(self, size="4m-ref"):
        return Spire1(size).eval().requires_grad_(False)

    @torch.no_grad()
    def test_teacher_parity(self):
        for table, weights in [(True, False), (False, True), (True, True)]:
            t = self._net()
            if table and weights:
                from spire1 import amd_attention, amd_fusion
                amd_attention.enable(t)
                amd_fusion.enable(t)
            a = self._net()
            keys = list(t.state_dict())
            with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
                before = t(self.x, self.m, (40, 16))
            fp32 = t(self.x, self.m)
            state = torch.get_rng_state()
            prepare(t, a, teacher_cache=table, bf16_cache=weights)
            self.assertEqual(keys, list(t.state_dict()))
            self.assertTrue(torch.equal(state, torch.get_rng_state()))
            with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
                after = teacher_outputs(t, self.x, self.m, (40, 16))
            full = t(self.x, self.m)
            for key in ("logits", "value"):
                torch.testing.assert_close(before[key], after[key], rtol=0, atol=0)
                torch.testing.assert_close(fp32[key], full[key], rtol=0, atol=0)

    @torch.no_grad()
    def test_snapshot_refresh(self):
        actor, fresh = self._net("19m-ref"), self._net("19m-ref")
        for m in (actor, fresh):
            enable_bf16_residual(m)
        keys = list(actor.state_dict())
        prepare(self._net(), actor, bf16_cache=True)
        self.assertEqual(keys, list(actor.state_dict()))
        target = flat_parameters(actor)
        ptrs = [b.data_ptr() for b in actor.buffers()]
        target.copy_(flat_parameters(fresh))
        refresh(actor)
        self.assertEqual(ptrs, [b.data_ptr() for b in actor.buffers()])
        for enabled in (True, False):
            with torch.autocast("cpu", dtype=torch.bfloat16, enabled=enabled, cache_enabled=False):
                actual = actor(self.x, self.m, (40, 16), actor_only=True)
                reference = fresh(self.x, self.m, (40, 16), actor_only=True)
            for key in reference:
                torch.testing.assert_close(actual[key], reference[key], rtol=0, atol=0)

    def test_learner_rejected(self):
        with self.assertRaises(ValueError):
            prepare(Spire1("tiny"), None, teacher_cache=True)
