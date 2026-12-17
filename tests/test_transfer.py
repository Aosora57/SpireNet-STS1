import unittest

import torch
from torch.nn import functional as F

from spire1.env import ROOT, native
from spire1.transfer import SOURCE, initialize, upstream


@unittest.skipUnless((ROOT / "vendor" / SOURCE).is_file(), "optional SpireNet release")
class TransferTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.src, cls.meta = upstream()
        cls.base, _ = initialize("scratch", 620)
        cls.blocks, cls.basic = initialize("blocks", 620)
        cls.net, cls.ext = initialize("pointer", 620)

    def test_preserve_non_transferred_parameters(self):
        self.assertEqual(self.basic["exact_values"], 2649472)
        self.assertEqual(self.ext["exact_values"], 2910016)
        self.assertEqual(self.ext["parameters"], 4262070)
        for model, meta in [(self.blocks, self.basic), (self.net, self.ext)]:
            for k, v in model.state_dict().items():
                if k.startswith("blocks."):
                    self.assertTrue(torch.equal(v, self.src[k]), k)
                elif k not in meta["copied"] and k not in meta["adapted"]:
                    self.assertTrue(torch.equal(v, self.base.state_dict()[k]), k)
        self.assertEqual(len(self.basic["copied"]), 40)
        self.assertNotIn("value_head.0.weight", self.ext["copied"])

    def test_solo_condition(self):
        w = self.src
        c = (
            w["cond_asc.weight"][0]
            + w["cond_seats.weight"][1]
            + w["cond_char.weight"][self.meta["ironclad"]]
        )
        c = F.linear(c, w["cond_mlp.0.weight"], w["cond_mlp.0.bias"])
        c = F.linear(F.gelu(c, approximate="tanh"), w["cond_mlp.2.weight"], w["cond_mlp.2.bias"])
        v = self.net.structured.cond(self.net.seat.weight[1] + self.net.asc.weight[0])
        torch.testing.assert_close(c, v, atol=1e-8, rtol=1e-5)

    def test_score_matches_for_shared_references(self):
        net, w = self.net, self.src
        src, tgt, seat, glob, kind = torch.randn(5, 16, 224).unbind()
        refs = F.linear(torch.cat((src, tgt, seat), 1), w["act_refs.weight"])
        a = kind + refs + F.linear(glob, w["act_ctx.weight"])
        h = F.linear(F.layer_norm(a, (224,)), w["act_score.1.weight"], w["act_score.1.bias"])
        exp = F.linear(F.gelu(h, approximate="tanh"), w["act_score.3.weight"])
        branch = kind + net.src(src) + net.tgt(tgt)
        ctx = net.query(torch.cat((glob, seat), 1))
        got = net.score(net.structured.action(branch[:, None], ctx))[:, 0]
        torch.testing.assert_close(exp, got, rtol=2e-5, atol=2e-5)

    def test_native_finetuning(self):
        env = native.Env()
        env.reset(20261216, 0, False, "ironclad")
        self.assertEqual(int(env.observe()[1697]), 1)
        for model in (self.net, self.blocks):
            model.zero_grad(set_to_none=True)
            out = model(torch.tensor(env.observe())[None], torch.tensor(env.mask())[None])
            p = out["logits"].softmax(1)
            self.assertTrue(torch.isfinite(p).all())
            self.assertEqual(float(p[~out["legal"]].detach().sum()), 0)
            (p.square().sum() + out["value"].sum()).backward()
            for layer in model.blocks:
                norm = layer.qkv.weight.grad.norm()
                self.assertTrue(torch.isfinite(norm) and norm > 0)
