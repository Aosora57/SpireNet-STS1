import unittest
import numpy as np
import torch
from spire1.env import native
from spire1.model import Spire1
from spire1.train import distribution, targets, rewards, GAMMA, Curriculum
from spire1.evaluate import play, paired


class TestSpire(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        obs = []
        masks = []
        for i, hero in enumerate(("ironclad", "silent", "defect", "watcher")):
            e = native.Env()
            e.reset(37482 + i, i * 5, False, hero)
            for j in range(20):
                if j in (0, 2, 6, 9, 14):
                    obs.append(e.observe().copy())
                    masks.append(e.mask().copy())
                a = int(np.flatnonzero(e.mask())[0])
                if not e.step(a):
                    raise RuntimeError("invalid")
                if e.done:
                    break
        cls.x = torch.tensor(np.stack(obs))
        cls.m = torch.tensor(np.stack(masks)).bool()
        torch.manual_seed(217)
        cls.model = Spire1("tiny").eval()

    @torch.no_grad()
    def test_all_heroes_and_masking(self):
        z = self.model(self.x, self.m)
        legal = self.m
        self.assertTrue(torch.equal(torch.isfinite(z["logits"]), legal))
        for eps in (0, 0.1):
            probs = distribution(z["logits"], legal, self.x, eps)
            self.assertEqual(float(probs[~legal].sum()), 0)
            torch.testing.assert_close(probs.sum(1), torch.ones(len(legal)))
        for i in (0, 3, 5, 10, 14):
            single = self.model(self.x[i : i + 1], self.m[i : i + 1])
            for k in z:
                torch.testing.assert_close(z[k][i], single[k][0], atol=2e-5, rtol=1e-5)
        with self.assertRaises(ValueError):
            self.model(self.x, torch.zeros_like(legal))
        bins = self.model.value_dist(torch.linspace(-3, 3, 20))
        torch.testing.assert_close(bins.sum(-1), torch.ones(20))
        self.assertEqual(bins.shape, (20, 51))

    def test_zero_initial_text_and_grad(self):
        torch.manual_seed(217)
        text = Spire1("tiny", True)
        self.assertEqual(int((text.text_table.abs().sum(1) > 0).sum()), 358)
        for name, param in self.model.named_parameters():
            self.assertTrue(torch.equal(param, dict(text.named_parameters())[name]))
        a = self.model(self.x, self.m)
        b = text(self.x, self.m)
        self.assertTrue(torch.equal(a["logits"], b["logits"]))
        b["value"].sum().backward()
        self.assertGreater(text.language.weight.grad.norm().item(), 0)

    def test_terminal_and_fragment(self):
        x = torch.zeros(3, 1, 1761)
        x[1, 0, 7] = 1
        d = dict(
            value=torch.zeros(3, 1),
            reward=torch.tensor([[0.0], [1.0], [5.0]]),
            obs=x,
            end=torch.tensor([[False], [True], [False]]),
            next_battle=torch.tensor([[True], [False], [False]]),
            won=torch.tensor([[False], [True], [False]]),
            cut=torch.zeros(3, 1, dtype=torch.bool),
            next_hp=torch.tensor([[0.5], [0.4], [1.0]]),
            next_floor=torch.tensor([[1.0], [2.0], [0.0]]),
        )
        out = targets(d, torch.tensor([2.0]))
        torch.testing.assert_close(out["ret"][:, 0], torch.tensor([GAMMA, 1.0, 5 + 2 * GAMMA]))
        self.assertEqual(out["known"][:, 0].tolist(), [1, 1, 0])
        self.assertEqual(out["resolved"][:, 0].tolist(), [0, 1, 0])
        d["cut"][1] = True
        self.assertEqual(targets(d, torch.zeros(1))["known"].sum().item(), 0)

    def test_reward(self):
        x = np.zeros((2, 1761), np.float32)
        x[:, 0:2] = 80
        x[:, 7] = 1
        x[:, 8] = [4, 7]
        y = x.copy()
        y[:, 7] = 0
        got = rewards(x, y, np.array([False, True]), np.array([False, True]))
        np.testing.assert_allclose(got, [0.02 + 0.1 * (GAMMA - 1), 1.0], atol=1e-6)

    def test_promotion(self):
        c = Curriculum(19)
        ep = lambda won: dict(won=won, truncated=False)
        self.assertFalse(c.ingest([ep(False)] * 170 + [ep(True)] * 29))
        self.assertTrue(c.ingest([ep(True)]))
        self.assertEqual(c.asc, 20)
        self.assertFalse(c.ingest([ep(True)] * 200))

    def test_panel_reproducible(self):
        a = play(self.model, [5000, 5001], "ironclad", 0, cap=30)
        b = play(self.model, [5000, 5001], "ironclad", 0, cap=30)
        self.assertEqual(a, b)
        self.assertEqual(paired(a, b)["mean_floor"], 0)
        with self.assertRaises(ValueError):
            paired(a, b[::-1])
        self.assertTrue(any(e["truncated"] for e in a))


if __name__ == "__main__":
    unittest.main()
