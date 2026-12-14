"""Frozen retrieval K/V and exact position in the two simulated continuations."""
import hashlib
import torch
from torch.nn import functional as F
from paired import HORIZON

def support(groups,steps):
    # A photo on both sides serves as shared map context. Only points unique
    # to a side AND absent from the rival preview can explain its advantage.
    assert all(a and s and a[0]==s[0] and len(a)<=6 and len(s)<=HORIZON for a,s in zip(groups,steps))
    exclusive=[];matches=[];permutation=[]
    for side in range(2):
        ids=groups[side];opposed=set(groups[1-side])|set(steps[1-side])
        padded=ids+[None]*(6-len(ids))
        exclusive.append([v is not None and v not in opposed for v in padded])
        matches.append([[v is not None and t<len(steps[side]) and v==steps[side][t] for v in padded] for t in range(HORIZON)])
    ordered=sorted(set(groups[0]+groups[1]),key=lambda k:hashlib.sha256(k.encode()).digest())
    replacement=dict(zip(ordered,ordered[1:]+ordered[:1]))
    flat=sum((s+[None]*(6-len(s)) for s in groups),[])
    for j,v in enumerate(flat):
        k=flat.index(replacement[v]) if v is not None else j
        assert v is None or flat[k]!=v
        permutation.append(k)
    return exclusive,matches,permutation

def geometry(items,device):
    flag,align,wrong=zip(*(support(g,s) for g,s in items))
    return dict(exclusive=torch.tensor(flag,device=device),aligned=torch.tensor(align,device=device),rotation=torch.tensor(wrong,device=device))

@torch.no_grad()
def encode(net,x,m):
    # Same Q/K/V and space-time prior as the previous competitive model. Remove
    # the native action prior here: the choice head already models this margin.
    mem=m['memory'].float();mask=m['valid'].unsqueeze(-1)
    center=(mem*mask).sum((1,2),keepdim=True)/mask.sum((1,2),keepdim=True)
    tokens=F.layer_norm(mem-center,(768,))
    v=net.value(tokens)
    _,weights=net(x,m,'blind')
    l=weights.clamp_min(1.e-12).log()
    odds=l[...,:-1]-l[...,-1:]
    return dict(values=v,odds=odds,valid=m['valid'])
