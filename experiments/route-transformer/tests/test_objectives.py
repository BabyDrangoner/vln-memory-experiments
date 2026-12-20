"""Small CPU tests. Use the same imports as fit.py. No simulator or datasets required."""
import unittest
import torch
from fit import objectives
from model import Router


def toy():
    # Two rollouts. Episode one had a successful middle STOP and then left.
    # The second never entered the region. Index -1 denotes episode padding.
    x=dict(gm=torch.tensor([[1,1,0],[1,1,1],[1,1,1],[1,0,0]],dtype=torch.bool),
           meters=torch.tensor([[7.,4.,1.e4],[1.,5.,6.],[5.,1.,2.],[9.,1.e4,1.e4]]),
           tf=torch.tensor([[0.,5.,0.],[1.,5.,0.],[4.,0.,1.],[2.,0.,0.]]),
           success=torch.tensor([False,False]),end=torch.tensor([2,3]),
           idx=torch.tensor([[0,1,2],[3,-1,-1]]))
    return x,x['tf'].clone().requires_grad_()


class LossTest(unittest.TestCase):
    def test_moving_back_to_near_stop(self):
        x,z=toy()
        loss=objectives(z,x)
        self.assertLess(abs(float(loss[0].detach())),1.e-6)
        temporal=torch.autograd.grad(loss[2],z,retain_graph=True)[0]
        self.assertLess(temporal[1,0].item(),0.)
        self.assertGreater(temporal[2,0].item(),0.)
        self.assertFalse(bool(temporal[3].any()))
        step=torch.autograd.grad(loss[1],z,retain_graph=True)[0]
        self.assertLess(step[1,0].item(),0.)
        self.assertLess(step[2,1].item(),0.)
        self.assertLess(step[2,2].item(),0.)
        self.assertGreater(step[2,0].item(),0.)
        region=torch.autograd.grad(loss[3],z)[0]
        self.assertFalse(bool(region[3].any()))

    def test_padding_and_revisit(self):
        x,z=toy()
        x['idx'][0]=torch.tensor([0,2,-1])  # early hit was overwritten
        loss=objectives(z,x)
        self.assertEqual(float(loss[2].detach()),0.)
        changed=z.masked_fill(~x['gm'],1000.)
        torch.testing.assert_close(objectives(changed,x),loss)
        loss.sum().backward()
        self.assertTrue(torch.isfinite(z.grad).all())
        self.assertFalse(bool(z.grad[~x['gm']].any()))

    def test_policy_is_not_reinitialized(self):
        m=Router()
        old=m.policy.weight.detach().clone()
        m.configure(3,initialize=False)
        torch.testing.assert_close(old,m.policy.weight,rtol=0.,atol=0.)
        self.assertEqual(sum(p.numel() for p in m.parameters() if p.requires_grad),1864129)
        self.assertFalse(m.g_read.weight.requires_grad or m.l_read.weight.requires_grad)

if __name__=='__main__':unittest.main()
