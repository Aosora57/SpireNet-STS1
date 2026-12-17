import json
from pathlib import Path
import unittest
import numpy as np
import torch
from spire1.env import native
from spire1.model import policy_mask,Spire1
from spire1.stalls import CombatProgress
from spire1.s36 import ema_rate,rollout_dist
from spire1.train import distribution

class TestSelection(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.agent=Spire1('tiny').eval()
        cls.cases=json.loads(Path(__file__).with_name('selection.json').read_text('utf8'))

    @torch.inference_mode()
    def test_real_gamble_and_exhaust(self):
        for task,case in self.cases.items():
            env=native.Env()
            env.reset(case['seed'],0,False,'ironclad')
            for action in case['before']:
                self.assertTrue(env.step(action))
            obs=torch.tensor(env.observe())[None]
            mask=torch.tensor(env.mask())[None].bool()
            self.assertEqual(int(obs[0,26]),int(task))
            self.assertTrue(mask[0,case['undo']])
            out=self.agent(obs,mask)
            legal=out['legal']
            self.assertFalse(legal[0,case['undo']])
            self.assertTrue(legal[0,145])
            self.assertTrue(torch.isneginf(out['logits'][0,case['undo']]))
            for p in (rollout_dist(out['logits'],legal,obs),distribution(out['logits'],mask,obs,.05)):
                self.assertEqual(float(p[0,case['undo']]),0)
                self.assertAlmostEqual(float(p.sum()),1,places=5)
            # Even if the policy always picks the leftmost card, it terminates.
            for _ in range(11):
                obs=torch.tensor(env.observe())[None]
                mask=torch.tensor(env.mask())[None].bool()
                legal=policy_mask(obs,mask)
                choice=int(torch.nonzero(legal[0])[0,0])
                self.assertTrue(env.step(choice))
                if choice==145:break
            else:self.fail("selector failed to commit")

    def test_required_counts_and_same_card_different_slots(self):
        # Discard and Meditate require exactly K picks. Before the last pick
        # the confirm action must remain illegal, even with duplicates.
        x=torch.zeros(2,1761)
        x[:,7]=1;x[:,905]=2;x[:,26]=torch.tensor([21,13])
        x[:,27]=2;x[:,28]=1
        z=x[:,322:706].reshape(2,64,6)
        z[:,:2,0]=1;z[:,:2,1]=240;z[:,0,3]=1
        mask=torch.zeros(2,146,dtype=torch.bool)
        mask[:,81:83]=True
        self.assertEqual(policy_mask(x,mask).nonzero().tolist(),[[0,82],[1,82]])
        x[:,28]=2;z[:,1,3]=1;mask[:,145]=True
        self.assertEqual(policy_mask(x,mask).nonzero().tolist(),[[0,145],[1,145]])
        self.assertTrue(mask[:,81:83].all())

    def test_shop_single_choice_and_non_hand_piles(self):
        x=torch.zeros(4,1761)
        x[:,322]=1;x[:,325]=1
        x[:,28]=torch.tensor([0.,0.,1.,1.])
        x[:,905]=torch.tensor([0.,2.,2.,2.])
        x[:,7]=torch.tensor([0.,1.,1.,1.])
        x[:,26]=torch.tensor([0.,2.,23.,13.])
        mask=torch.zeros(4,146,dtype=torch.bool)
        mask[:,81:83]=True
        self.assertEqual(policy_mask(x,mask)[:,81].tolist(),[True,True,False,False])
        self.assertTrue(policy_mask(x,mask)[:,82].all())

    def test_stall_reset_and_legality(self):
        tracker=CombatProgress()
        x=np.zeros(1761,dtype='f');x[7]=1;x[905]=1;x[994]=40;x[902]=1
        self.assertFalse(tracker.stalled(x))
        x[902]=12;self.assertFalse(tracker.stalled(x))
        x[902]=13;self.assertTrue(tracker.stalled(x))
        x[905]=2;self.assertFalse(tracker.stalled(x))
        x[905]=1;x[994]=39;self.assertFalse(tracker.stalled(x))
        x[902]=25;self.assertTrue(tracker.stalled(x))
        x[3]+=1;self.assertFalse(tracker.stalled(x))
        logits=np.full(146,-np.inf);logits[80]=0
        self.assertEqual(tracker.sample(logits,np.random.default_rng(0)),80)

    def test_s36_schedule(self):
        self.assertAlmostEqual(ema_rate(.998,0),.90)
        self.assertAlmostEqual(ema_rate(.998,10000),.002)
        x=torch.zeros(3,1761);x[:,6]=torch.tensor([5,7,9])
        z=torch.tensor([[0.,-100.,-torch.inf]]).expand(3,3)
        probs=rollout_dist(z,torch.isfinite(z),x)
        torch.testing.assert_close(probs[:,1],torch.tensor([.005,.015,0.]))
        self.assertFalse(probs[:,2].any())
