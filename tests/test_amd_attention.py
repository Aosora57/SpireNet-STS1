"""CPU-only numerical checks of the optional short-sequence attention path."""

import unittest

import torch
from torch.nn import functional as F

from spire1.amd_attention import attention, enable
from spire1.model import Spire1


class AttentionTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(193)
        torch.set_num_threads(2)

    def test_masked_forward_and_gradient(self):
        for h, width, length in [(8, 48, 40), (7, 32, 96)]:
            # Same noncontiguous slices as Block.forward.
            packed = torch.randn(3, length, 3, h, width).bfloat16().requires_grad_()
            q, k, v = packed.permute(2, 0, 3, 1, 4)
            valid = torch.arange(length)[None, :] < torch.tensor([[2], [length // 2], [length]])
            mask = valid[:, None, None, :]
            with torch.backends.mkldnn.flags(enabled=False):
                y = attention(q, k, v, mask)
                target = F.scaled_dot_product_attention(q.float(), k.float(), v.float(), mask)
                dy = torch.randn_like(y)
                grad, = torch.autograd.grad(y, packed, dy)
                ref, = torch.autograd.grad(target, packed, dy.float())
            self.assertEqual(y.dtype, q.dtype)
            self.assertTrue(torch.isfinite(grad).all())
            self.assertTrue((grad[:, :, 1:][~valid] == 0).all())
            for trial, expected in [(y, target), (grad, ref)]:
                delta = (trial.float() - expected.float()).norm()
                self.assertLess(delta.item(), 0.02 * expected.float().norm().item())

    def test_checkpoint_and_full_precision(self):
        net = Spire1("4m-ref")
        state = net.state_dict()
        self.assertEqual(enable(net), 4)
        net.load_state_dict(state, strict=True)
        block = net.blocks[0]
        q, k, v = torch.randn(3, 2, 7, 40, 32)
        mask = torch.ones(2, 1, 1, 40, dtype=torch.bool)
        self.assertTrue(torch.equal(block.amd_attention(q, k, v, mask),
                                    F.scaled_dot_product_attention(q, k, v, mask)))
