import unittest
import torch
from spire1.env import native
from spire1.model import Spire1
from spire1.s36 import kick_terms, kick_weight, rollout_dist


class TestReference(unittest.TestCase):
    def test_preset_and_public_batch(self):
        torch.set_num_threads(2)
        e = native.Env()
        e.reset(73000123, 0, False, "ironclad")
        obs = []
        mask = []
        for i in range(12):
            obs.append(torch.from_numpy(e.observe().copy()))
            mask.append(torch.from_numpy(e.mask().copy()).bool())
            if not e.step(int(mask[-1].nonzero()[0].item())):
                self.fail("illegal")
        x = torch.stack(obs)
        m = torch.stack(mask)
        net = Spire1("19m-ref")
        self.assertEqual(sum(v.numel() for v in net.parameters()), 19446902)
        self.assertEqual(sum(v.numel() for v in net.blocks.parameters()), 14982144)
        out = net(x, m)
        self.assertTrue(torch.equal(out["legal"], out["logits"].isfinite()))
        with torch.no_grad():
            for i in (0, 5):
                single = net(x[i : i + 1], m[i : i + 1])
                torch.testing.assert_close(out["logits"][i], single["logits"][0], atol=2e-5, rtol=1e-5)
        loss = out["value"].sum() + out["logits"][out["legal"]].sum()
        loss.backward()
        for name, p in net.structured.named_parameters():
            self.assertIsNotNone(p.grad, name)
            self.assertTrue(torch.isfinite(p.grad).all(), name)

    def test_teacher_and_fade(self):
        self.assertEqual([kick_weight(i, 4, 4) for i in range(4, 9)], [0.75, 0.5, 0.25, 0.0, 0.0])
        self.assertEqual(kick_weight(9000, None, 1200), 1.0)
        x = torch.zeros(2, 1761)
        x[0, 6] = 1
        x[1, 7] = 1
        logits = torch.tensor([[0.0, 1.0, -torch.inf], [0.0, -torch.inf, -torch.inf]], requires_grad=True)
        legal = logits.isfinite()
        z = {"logits": logits, "value": torch.tensor([0.2, 0.4])}
        t = {
            "logits": torch.tensor([[2.0, 3.0, 100.0], [2.0, 3.0, 100.0]]),
            "value": torch.tensor([0.6, 0.4]),
        }
        pi, v = kick_terms(z, t, x, legal, torch.tensor([1.0, 0.0]), 2)
        p = logits[0, :2].softmax(0)
        q = p * 0.95 + 0.025
        torch.testing.assert_close(pi, (q * (q.log() - p.log())).sum(), atol=1e-6, rtol=1e-6)
        self.assertAlmostEqual(float(v), 0.08, places=5)
        pi.backward()
        self.assertFalse(logits.grad[~legal].any())
        self.assertTrue(logits.grad.isfinite().all())
        self.assertFalse(rollout_dist(logits, legal, x, True)[~legal].any())
        both = torch.zeros(2, 3, dtype=torch.bool)
        both[:, :2] = True
        p = rollout_dist(logits[:1].expand(2, -1), both, x, True)
        self.assertGreater(float(p[1, 1].detach()), float(p[0, 1].detach()))
