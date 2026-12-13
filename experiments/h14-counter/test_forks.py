"""Standalone CPU tests with synthetic graphs. No scene data, H14 weights or GPU needed."""
import types,sys,unittest
from pathlib import Path
import numpy as np
import torch
from assemble import source
root=Path(__file__).resolve().parent
sys.path[:0]=[str(root/'core'),str(root/'net')]
from forks import fork_at
from data import censored

pair=types.ModuleType('frozen_input')
exec(compile(source(),'<assembled>','exec'),vars(pair))

def scores(node,choices):
    return dict(fused=list(choices.items()),local=list(choices.items()),
                glob=list(choices.items())+[(node,0.)],w=.55)

class Tests(unittest.TestCase):
    def setUp(self):
        self.bank={'r':[(0,0,0),{'a','b'}],'a':[(1,0,0),{'r','z'}],
                   'b':[(0,1,0),{'r','z'}],'z':[(1,1,0),{'a','b'}]}
        self.f=dict(t=0,a='a',b='b',origin='r',first_path=['a'],second_path=['b'],clock=4)
        self.logits={None:-1.,'a':2.,'b':1.}
        self.prefix=[scores('r',self.logits)]
        self.F=[[('a',scores('a',{None:0.,'z':4.})),('z',scores('z',{None:3.,'b':-2.}))],
                [('b',scores('b',{None:2.,'z':3.})),('z',scores('z',{None:5.,'a':-3.}))]]

    def test_symmetric(self):
        torch.manual_seed(417)
        f=self.f;rev=dict(f,a='b',b='a',first_path=['b'],second_path=['a'])
        a,b=[pair.inputs(x,self.bank,self.prefix,['r'],s,35) for x,s in ((f,self.F),(rev,self.F[::-1]))]
        self.assertEqual(a[2].sum(),2)
        for j in range(4):np.testing.assert_allclose(a[j],b[j][::-1])
        np.testing.assert_allclose(a[-1],b[-1])
        X=pair.tensors([a,b],'cpu')
        for kind in ('factored','unlinked','flat','root'):
            net=pair.ForkNet(kind).eval()
            p,d=net(*X)
            torch.testing.assert_close(p[0],p[1,[0,2,1,3]])
            torch.testing.assert_close(d[0],-d[1])
            if kind=='factored':
                torch.testing.assert_close(p.exp().sum(1),torch.ones(2))
            pad=X[0].clone();pad[~X[1]]=50
            q,k=net(pad,*X[1:])
            torch.testing.assert_close(q,p);torch.testing.assert_close(k,d)

    def test_unknown_stops_without_observation(self):
        future=scores('a',{None:0.,'unknown':3.})
        record={'events':[dict(event='memory_forward'),dict(event='memory_forward',decision=1,
            virtual_vp='a',source_stamp=2,current_clock=4)],'evidence':self.prefix+[future]}
        stamps={'a':(2,'earlier')}
        self.assertEqual(censored(record,self.f,'a',self.bank,stamps),[('a',future)])
        # Moving the source stamp beyond the fork must fail, even if a photo exists later.
        with self.assertRaises(AssertionError):
            censored(record,self.f,'a',self.bank,{'a':(5,'later')})

    def test_trigger(self):
        fake=types.SimpleNamespace
        g=fake(graph=fake(path=lambda v,u:[u]))
        pool=fake(photos={x:dict(origin_iid='old') for x in ('a','b')})
        call=lambda t,raw:fork_at('r',t,g,raw,pool,'now')
        self.assertEqual(call(0,self.logits),('a','b',['a'],['b']))
        self.assertIsNone(call(14,self.logits))
        self.assertIsNone(call(1,dict(self.logits,a=5.)))
        self.assertIsNone(call(1,{None:4.,'a':3.,'b':2.}))
        pool.photos['a']['origin_iid']='now'
        self.assertIsNone(call(1,self.logits))
        pool.photos['a']['origin_iid']='old'
        g.graph.path=lambda v,u:['hall',u]
        self.assertIsNone(call(1,self.logits))

if __name__=='__main__':unittest.main()
