"""Synthetic invariants. No simulator, dataset or checkpoint required."""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
from route import RouteFormer, collate
from features import neighborhood


def row(n, length):
    hops = torch.full((2,n),9,dtype=torch.long)
    hops[:, :4] = torch.tensor([[0,9,1,3],[9,0,2,1]])
    return dict(text=torch.randn(length,768).half(), memory=torch.randn(n,768).half(),
                anchor=torch.tensor([0,1]), hop=hops, prior=torch.tensor([.8,-.8]),
                geometry=torch.randn(2,18), relation=torch.randn(5))


class RouteTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(470)
        torch.set_num_threads(1)
        cls.model = RouteFormer().eval()

    @torch.inference_mode()
    def test_padding_and_symmetry(self):
        a,b = row(5,3),row(8,12)
        inv = dict(a)
        for k in ('anchor','geometry','hop','prior'):
            inv[k] = a[k].flip(0)
        out = self.model(collate([a,b,inv],'cpu'))
        expected = self.model(collate([a],'cpu'))
        for k,v in out.items():
            torch.testing.assert_close(expected[k][0],v[0],rtol=1e-5,atol=2e-6)
            torch.testing.assert_close(v[0] if k=='diff' else v[0].flip(0),v[2],rtol=1e-5,atol=2e-6)
        self.assertTrue((out['spl'] <= out['sr'].sigmoid()).all())
        torch.testing.assert_close(out['utility'],out['sr'].sigmoid()+.15*out['spl'])

    @torch.inference_mode()
    def test_masked_and_ablated_inputs(self):
        x = collate([row(6,8)],'cpu')
        def run(mode='full'):
            return self.model(x,mode)['utility']
        expected, skip, no_relation = run(), run('no_memory'), run('no_relation')
        x['memory'][:,4:] = torch.randn_like(x['memory'][:,4:])*10
        torch.testing.assert_close(run(), expected)
        x['relation'] *= 8
        torch.testing.assert_close(run('no_relation'),no_relation)
        saved = run('no_memory')
        x['memory'][:,2:] = torch.randn_like(x['memory'][:,2:])
        torch.testing.assert_close(run('no_memory'),saved)
        self.assertTrue(torch.isfinite(skip).all())

    def test_three_radii(self):
        x = collate([row(5,4)],'cpu')
        x['memory'].requires_grad_()
        states=[]
        hooks=[l.register_forward_hook(lambda m,a,y:states.append(y)) for l in self.model.decoder]
        try:
            x['hop'][0,1,3]=9
            self.model(x)
            for i,z in enumerate(states):
                g = torch.autograd.grad(z.square().sum(), x['memory'], retain_graph=True)[0]
                self.assertEqual(bool(g[0,3].abs().sum()>0),i==2)
                self.assertEqual(float(g[0,4].abs().sum()),0.)
        finally:
            for hook in hooks:
                hook.remove()

    def test_directed_memory(self):
        edges = dict(a=['b','r','h','current','unknown'],b=[],r=[],h=['j'],j=['k'],k=['l'],l=[])
        pool=SimpleNamespace(photos={k:dict(origin_iid='old') for k in edges},graph=edges)
        pool.photos['current']=dict(origin_iid='now')
        self.assertEqual(neighborhood(pool,'r','a','b','now'),dict(a=0,h=1,j=2,k=3))


if __name__=='__main__':
    unittest.main()
