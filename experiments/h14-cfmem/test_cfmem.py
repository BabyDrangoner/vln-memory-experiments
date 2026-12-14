"""Synthetic, CPU-only tests. No data, checkpoints or simulator required."""
import unittest
import torch
from evidence import geometry
from value import Value
from direction import Direction
from replay import outcome

class Cases(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(12)
        torch.set_num_threads(1)
        groups=[['a','c','d'],['b','c','e']]
        steps=[['a','d'],['b','d','c']]
        f=geometry([(groups,steps)],'cpu')
        f.update(valid=torch.tensor([[[True]*3+[False]*3]*2]),
                 values=torch.randn(1,2,6,32),odds=torch.randn(1,2,4,6),
                 preview=torch.randn(1,2,7,22),side=torch.randn(1,2,42),
                 context=torch.randn(1,15),match=torch.zeros(1,2,7,7),
                 mask=torch.arange(7)[None,None,:]<torch.tensor([[[2],[3]]]))
        # The branch feature is tanh((logit_this-logit_other)/2).
        f['side'][0,:,0]=torch.tensor([.2,-.2])
        f['match'][0,:,1,1]=1
        self.x=f
        self.model=Value().eval()
        with torch.no_grad():self.model.residual.weight.normal_()

    def test_exclusive(self):
        x=self.x
        self.assertEqual(x['exclusive'][0,:,:3].tolist(),[[True,False,False],[True,False,True]])
        self.assertTrue(x['aligned'][0,0,1,2])
        self.assertFalse(x['exclusive'][0,0,2])
        self.assertEqual(x['rotation'][0,1],x['rotation'][0,7])
        self.assertNotIn(int(x['rotation'][0,1]),(1,7))

    def test_null_exact(self):
        x=dict(self.x,exclusive=torch.zeros_like(self.x['exclusive']))
        a,b=self.model(x,'off')
        c,d,weights=self.model(x,'exclusive',trace=True)
        self.assertTrue(torch.equal(a,c) and torch.equal(b,d))
        self.assertEqual(int(weights.count_nonzero()),0)

    def test_payload_only(self):
        p,_,a=self.model(self.x,'exclusive',trace=True)
        q,_,b=self.model(self.x,'shuffle',trace=True)
        self.assertTrue(torch.equal(a,b))
        self.assertFalse(torch.equal(p,q))
        valid=self.x['exclusive'].unsqueeze(2)&self.x['mask'].unsqueeze(-1)
        self.assertTrue(torch.equal(a>0,valid))

    def test_no_prior(self):
        p,d=self.model(self.x,'nokey')
        q,e=self.model(dict(self.x,odds=self.x['odds']+100),'nokey')
        self.assertTrue(torch.equal(p,q) and torch.equal(d,e))

    def test_symmetry(self):
        x=self.x
        swapped={k:(v.flip(1) if k not in ('rotation','context') else v) for k,v in x.items()}
        for mode in ('exclusive','all','nokey','off','unlinked'):
            p,d=self.model(x,mode)
            q,e=self.model(swapped,mode)
            torch.testing.assert_close(p,q[:,[0,2,1,3]])
            torch.testing.assert_close(d,-e)

    def test_frozen_risk(self):
        model=Direction().eval()
        with torch.no_grad():model.direction.weight.normal_()
        p,_=model.base(self.x,'off')
        q,_=model(self.x)
        self.assertTrue(torch.equal(p[:,[0,3]],q[:,[0,3]]))
        torch.testing.assert_close(p[:,1:3].exp().sum(1),q[:,1:3].exp().sum(1))

    def test_consume_once(self):
        a=dict(success=0,spl=0.,ne=8.,meters=4.)
        b=dict(success=1,spl=.8,ne=1.,meters=7.)
        rows=[dict(iid='x',score=a,trials=[dict(j=0,t=1,second=b),dict(j=1,t=2,second=a)])]
        actual,actions=outcome(rows,[(.01,True),(.8,True)],.01)
        self.assertEqual((actual['successes'],actual['switches'],actions[0][1]),(1,1,1))

if __name__=='__main__':unittest.main()
