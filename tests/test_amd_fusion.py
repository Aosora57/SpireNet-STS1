"""CPU-only checks for the optional ROCm FiLM path."""

import unittest
from unittest.mock import Mock

import torch

from spire1.amd_fusion import enable, fused_film
from spire1.model import Spire1
from spire1.precision import enable_bf16_residual


class FilmFusionTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(431)
        torch.set_num_threads(2)

    def test_broadcast_and_backward(self):
        for dtype in (torch.float32, torch.bfloat16):
            with self.subTest(norm=dtype):
                norm = torch.randn(3, 40, 384, dtype=dtype, requires_grad=True)
                cond = torch.randn(3, 1, 4 * 384, dtype=torch.bfloat16, requires_grad=True)
                scale, bias, _, _ = cond.chunk(4, dim=-1)
                ref = norm * (1 + scale) + bias
                actual = fused_film(norm, scale, bias)
                self.assertEqual(actual.dtype, ref.dtype)
                torch.testing.assert_close(actual, ref, atol=0.04, rtol=0.008)
                grad = torch.randn_like(ref)
                expected = torch.autograd.grad(ref, (norm, cond), grad)
                observed = torch.autograd.grad(actual, (norm, cond), grad)
                for a, b in zip(observed, expected, strict=True):
                    torch.testing.assert_close(a, b, atol=0, rtol=0)

    def test_block_hook_and_checkpoint(self):
        net = Spire1("4m-ref")
        enable_bf16_residual(net)
        block = net.blocks[0]
        before = net.state_dict()
        ids = [id(p) for p in net.parameters()]
        x = torch.randn(2, 16, 224)
        cond = torch.randn(2, 64)
        mask = torch.ones(2, 1, 1, 16, dtype=torch.bool)
        ref = block(x, mask, cond)
        self.assertEqual(enable(net), len(net.blocks))
        net.load_state_dict(before, strict=True)
        self.assertEqual(ids, [id(p) for p in net.parameters()])
        block.amd_film = Mock(wraps=fused_film)
        torch.testing.assert_close(block(x, mask, cond), ref, rtol=0, atol=0)
        self.assertEqual(block.amd_film.call_count, 2)
        with torch.backends.mkldnn.flags(enabled=False):
            with torch.autocast("cpu", dtype=torch.bfloat16):
                y = block(x, mask, cond)
            y.float().square().mean().backward()
        self.assertEqual(y.dtype, torch.bfloat16)
        self.assertTrue(torch.isfinite(y).all())
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in block.parameters()))
