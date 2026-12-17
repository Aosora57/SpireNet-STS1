"""CPU tests of optional model precision paths and checkpoint compatibility."""

import copy
import unittest

import torch
from spire1.env import native
from spire1.model import Spire1
from spire1.precision import enable_fp8, enable_bf16_residual, encode_fp8


class TestPrecision(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(431)
        torch.set_num_threads(2)
        e = native.Env()
        e.reset(64520000, 0, False, "ironclad")
        self.x = torch.from_numpy(e.observe().copy())[None].repeat(4, 1)
        self.m = torch.from_numpy(e.mask().copy()).bool()[None].repeat(4, 1)
        self.net = Spire1("4m-ref")

    def test_scales(self):
        for dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
            for amp in (0, 1e-7, 1.0, 1e4):
                x = torch.randn(96, 224) * amp
                q, sc = encode_fp8(x, dtype)
                y = q.float() * sc
                self.assertTrue(torch.isfinite(y).all())
                self.assertLessEqual(float((x - y).norm()), float(0.07 * x.norm()))

    @unittest.skipUnless(
        hasattr(torch.nn.functional, "scaled_mm"), "native FP8 only available on training host"
    )
    def test_fp8_checkpoint(self):
        trial = copy.deepcopy(self.net)
        params = list(trial.parameters())
        self.assertEqual(enable_fp8(trial), 16)
        self.assertEqual([id(p) for p in params], [id(p) for p in trial.parameters()])
        self.net.load_state_dict(trial.state_dict(), strict=True)
        torch.testing.assert_close(self.net(self.x, self.m)["logits"], trial(self.x, self.m)["logits"])

    def test_residual(self):
        trial = copy.deepcopy(self.net)
        enable_bf16_residual(trial)
        self.net.load_state_dict(trial.state_dict(), strict=True)
        torch.testing.assert_close(self.net(self.x, self.m)["logits"], trial(self.x, self.m)["logits"])
        seen = []
        trial.blocks[-1].register_forward_hook(lambda mod, ins, out: seen.append(out.dtype))
        # Some desktop CPUs lack a oneDNN BF16 backward kernel. Use the native
        # implementation in this CPU-only check without changing production flags.
        with torch.backends.mkldnn.flags(enabled=False):
            with torch.autocast("cpu", dtype=torch.bfloat16):
                out = trial(self.x, self.m)
            self.assertEqual(seen, [torch.bfloat16])
            self.assertTrue(torch.equal(torch.isfinite(out["logits"]), out["legal"]))
            loss = out["value"].sum() + out["logits"][out["legal"]].sum()
            loss.backward()
        self.assertTrue(
            all(
                p.dtype == torch.float32 and (p.grad is None or torch.isfinite(p.grad).all())
                for p in trial.parameters()
            )
        )
