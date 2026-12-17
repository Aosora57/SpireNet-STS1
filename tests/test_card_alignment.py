"""Regression tests for the 4M transfer ablation and per-layer learning rates."""

import unittest

import torch

from spire1.align_train import StagedAdam, artifact, decode, group, scales, schedule
from spire1.card_align import DATA, aligned_inputs
from spire1.env import ROOT
from spire1.transfer import SOURCE, upstream


class ScheduleTest(unittest.TestCase):
    def test_only_tuned_backbone_changes_after_two_million(self):
        for n in range(0, 2_000_000, 25_000):
            self.assertEqual(scales(n, True, True), scales(n, True, False))
        self.assertEqual(scales(2_000_000, True, True), (0.2, 0.5))
        self.assertEqual(scales(2_000_000, True, False), (0.1, 0.25))
        self.assertEqual(scales(2_000_000, False), (1.0, 1.0))

    def test_unfreeze_boundaries(self):
        self.assertEqual(scales(99999, True), (0.0, 0.0))
        self.assertEqual(scales(100000, True), (0.0, 0.1))
        self.assertEqual(scales(250000, True), (0.05, 0.1))
        self.assertEqual(scales(500000, True), (0.1, 0.25))
        for n in range(0, 2000000, 25000):
            self.assertEqual(scales(n, False), (1.0, 1.0))
        self.assertEqual(group("cards.id.weight"), 0)
        self.assertEqual([group(f"blocks.{i}.ff1.weight") for i in range(4)], [1, 1, 2, 2])

    def test_actual_staged_update(self):
        for n in (0, 100000, 250000, 500000):
            p = [torch.nn.Parameter(torch.zeros(1)) for _ in range(3)]
            opt = StagedAdam([{"params": [q]} for q in p], lr=0.02, weight_decay=0.0)
            ratios = schedule(opt, n, True)
            # Simulate the KL brake from s36.learn() before optimizer.step().
            for g in opt.param_groups:
                g["lr"] = 0.003
            sum(p).sum().backward()
            opt.step()
            for r, q, g in zip(ratios, p, opt.param_groups, strict=True):
                self.assertAlmostEqual(q.item(), -0.003 * r, places=8)
                self.assertAlmostEqual(g["lr"], 0.003)
                self.assertEqual(q.requires_grad, r > 0)
                self.assertEqual(q in opt.state, r > 0)


@unittest.skipUnless(
    DATA.exists() and (ROOT / "vendor" / SOURCE).is_file(), "optional STS2 release and card data"
)
class AlignmentTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.table, cls.mask, cls.projection, cls.audit = aligned_inputs()
        cls.cards = {r["id2"]: r for r in cls.audit["cards"]}

    def test_ironclad_and_version_conflicts(self):
        self.assertEqual(self.audit["matched"], 40)
        self.assertEqual(self.audit["anchors"], 24)
        self.assertEqual(int(self.mask.sum()), 48)
        for tag, id1 in (
            ("STRIKE_IRONCLAD", "Strike_R"),
            ("DEFEND_IRONCLAD", "Defend_R"),
            ("BASH", "Bash"),
        ):
            item = self.cards[tag]
            self.assertTrue(item["accepted"])
            self.assertEqual(item["id1"], id1)
            for level in item["levels"]:
                self.assertEqual(level["sts1"], level["sts2"])
                self.assertEqual(level["target_1"], level["target_2"])
        self.assertIn("damage", self.cards["RAMPAGE"]["reasons"])
        self.assertFalse(self.cards["DEMON_FORM"]["accepted"])
        self.assertFalse(self.cards["TRUE_GRIT"]["accepted"])

    def test_no_padding_or_upgrade_collapse(self):
        self.assertTrue(torch.isfinite(self.table).all())
        self.assertEqual(self.table[[0, 371]].abs().sum().item(), 0.0)
        for r in self.cards.values():
            i = r["card1"]
            self.assertEqual(self.mask[i].item(), r["accepted"])
            self.assertEqual(self.mask[i + 371].item(), r["accepted"])
            if r["accepted"]:
                self.assertFalse(torch.equal(self.table[i], self.table[i + 371]))

    @unittest.skipUnless(artifact("aligned", 620).is_file(), "initialization not yet built")
    def test_equal_size_and_fresh_heads(self):
        src, _ = upstream()
        for seed in (620, 621, 622):
            init = decode(artifact("aligned", seed))
            b = decode(artifact("base", seed))["ema"]
            a = init["ema"]
            self.assertEqual(a.keys(), b.keys())
            for k, v in a.items():
                self.assertEqual(v.shape, b[k].shape)
                if group(k) > 0:
                    self.assertTrue(torch.equal(v, src[k]), k)
                elif k.startswith(
                    ("value_head.", "src.", "tgt.", "query.", "score.", "act_kind.", "cards.prior.")
                ):
                    self.assertTrue(torch.equal(v, b[k]), k)
            torch.testing.assert_close(
                a["project.weight"], self.projection * init["transfer"]["projection_scale"]
            )
            self.assertFalse(torch.equal(a["cards.id.weight"], b["cards.id.weight"]))
