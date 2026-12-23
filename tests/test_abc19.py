import unittest
import torch
from spire1.s36 import kick_terms, confidence_stats, summarize


class ConfidenceTests(unittest.TestCase):
    def test_bounds_and_single_legal(self):
        q = torch.tensor([[.5,.5],[.55,.45],[.65,.35],[1.,0.]])
        w, stats = confidence_stats(q, torch.tensor([1,1,1,0]), "adaptive", 1.5)
        torch.testing.assert_close(w, torch.tensor([.75,1.125,1.5,1.5]))
        self.assertAlmostEqual(float(stats[2]), 3.375, places=5)
        self.assertEqual(float(stats[0]), 3)

    def test_raw_margin_smoothing_and_gradient(self):
        x = torch.zeros(3, 8)
        x[1, 6] = 1
        mask = torch.tensor([[1,1,0],[1,1,0],[1,0,0]], dtype=torch.bool)
        q = torch.tensor([[.5,.5,1.],[.55,.45,1.],[1.,1.,1.]])
        t = dict(logits=q.log(), value=torch.tensor([.2,.5,.6]))
        l = torch.tensor([[.1,.3,0.],[.1,.8,0.],[.7,.2,0.]], requires_grad=True)
        v = torch.tensor([.2,.1,.3], requires_grad=True)
        z = dict(logits=l.masked_fill(~mask,-torch.inf), value=v)
        w = torch.tensor([.5,.5,0.])
        pi, mse = kick_terms(z,t,x,mask,w,3)
        raw, val, fixed, _ = kick_terms(z,t,x,mask,w,3,mode="fixed",coefficient=1.34)
        torch.testing.assert_close(fixed, 1.34*pi,rtol=0,atol=0)
        torch.testing.assert_close(raw,pi)
        torch.testing.assert_close(val,mse)
        raw, val, weighted, stats = kick_terms(z,t,x,mask,w,3,mode="adaptive")
        expected = q[:2,:2].clone()
        expected[1] = expected[1]*.95+.025
        kl = (expected*(expected.log()-l[:2,:2].log_softmax(1))).sum(1)
        torch.testing.assert_close(weighted, .5*(.75*kl[0]+1.125*kl[1]))
        torch.testing.assert_close(val,mse)
        torch.testing.assert_close(raw,pi)
        (weighted+.25*val).backward()
        self.assertTrue(torch.isfinite(l.grad).all())
        self.assertEqual(float(l.grad[~mask].abs().sum()),0.)
        torch.testing.assert_close(v.grad, (v.detach()-t["value"])/6)
        self.assertAlmostEqual(float(stats[2]),1.875,places=5)

    def test_aggregate(self):
        stats = [3,.9,4.5,6.75,0,1,1,2,.4]
        rec = [0.]*8 + stats + [8.,.25]
        r = summarize([rec,rec])
        self.assertEqual(r["grad_norm"], 8.)
        self.assertEqual(r["lr_scale"], .25)
        self.assertEqual(r["gap_hist"], [0,2,0,2,2])
        self.assertEqual(r["mean_kick_pi"],1.5)
        self.assertNotIn("gap_hist",summarize([[0.]*10]))
