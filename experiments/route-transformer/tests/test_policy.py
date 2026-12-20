"""CPU checks, independent of MatterSim and any weights."""
import unittest
import torch
from train import cast,pack,objective
from model import Router


def sample(g,l,k):
    d=torch.tensor([i if i<l-1 or i==0 else -1 for i in range(g)])
    a=(d[:,None]==torch.arange(l)[None,:])
    a[d<0,-1]=True
    return dict(i=k,g=torch.randn(g,768).half(),l=torch.randn(l,768).half(),p=torch.randn(g,7).half(),
                a=a,d=d,dist=torch.rand(g,g).half(),tg=torch.randn(g),tl=torch.randn(l),tf=torch.randn(g),w=torch.tensor(.4))


class Tests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(22)
        torch.set_num_threads(1)
        self.net=Router().eval()
        self.tt=[torch.randn(i,768).half() for i in (7,17)]
        self.small=sample(4,3,0)
        self.x=cast(pack([self.small,sample(13,7,1)],self.tt,'cpu'))

    @torch.no_grad()
    def test_padding_and_no_teacher(self):
        single=cast(pack([self.small],self.tt,'cpu'))
        for stage in (1,2,3):
            out=self.net(self.x,stage)
            raw=self.net({k:v for k,v in single.items() if k not in ('tg','tl','tf','w')},stage)
            for k in raw:
                torch.testing.assert_close(out[k][0,:raw[k].size(1)],raw[k][0],atol=2e-6,rtol=1e-5)

    @torch.no_grad()
    def test_policy_permutation(self):
        x=cast(pack([self.small],self.tt,'cpu'))
        idx=[0,3,1,2]
        perm=dict(x)
        for k in ('g','gm','p','a','d'):
            perm[k]=x[k][:,idx]
        perm['dist']=x['dist'][:,idx][:,:,idx]
        torch.testing.assert_close(self.net(perm)['f'],self.net(x)['f'][:,idx],atol=2e-6,rtol=1e-5)

    def test_stage_freezing(self):
        for stage in (1,2,3):
            self.net.zero_grad(set_to_none=True)
            self.net.configure(stage)
            key=('g','l','f')[stage-1]
            mask=self.x['lm' if stage==2 else 'gm']
            loss=objective(self.net(self.x,stage)[key],self.x['t'+key],mask)
            loss.backward()
            for name,p in self.net.named_parameters():
                self.assertEqual(p.requires_grad,p.grad is not None,name)
                if p.grad is not None: self.assertTrue(p.grad.isfinite().all(),name)

    @torch.no_grad()
    def test_single_stop(self):
        stop=cast(pack([sample(1,1,0)],self.tt,'cpu'))
        self.net.g_read=None
        self.net.l_read=None
        self.assertTrue(self.net(stop)['f'].isfinite().all())

if __name__=='__main__':unittest.main()
