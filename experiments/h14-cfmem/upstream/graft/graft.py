"""Read from Memoir at H14 global layer 4, after visual-language attention, before the FFN."""
import torch
import math
import numpy as np
from torch import nn
from torch.nn import functional as F
import networkx as nx

def evidence(sim,keys,photos,graph,root,candidates):
    """Five-step spatial evidence indexed by *key*, with two separate source rows.
    Traversal may continue off the instruction graph, but not beyond known photographs.
    """
    assert len(set(candidates))==2 and all(x in photos for x in candidates)
    assert len(photos)==sim.shape[1] and sim.shape[0]==5
    assert root in photos and keys[0] is None
    nodes={v:j for j,v in enumerate(photos)}
    loc={v:j for j,v in enumerate(keys)}
    diff=(sim-sim.mean(1,keepdims=True))/np.maximum(.03,sim.std(1,keepdims=True))
    z=np.clip(diff,-3.,3.)
    out=np.zeros((2,len(keys)),np.float32)
    for i,start in enumerate(candidates):
        wave={start}
        seen={root}
        accum=[]
        for h in range(5):
            if not wave:break
            seen.update(wave)
            values=[]
            for v in sorted(wave):
                s=z[h,nodes[v]]
                if v in loc:out[i,loc[v]]=s/math.sqrt(1+h)
                values.append(s)
            # Log mean exp prevents preferring a larger house or a busier fork by count.
            accum.append(math.log(float(np.exp(values).mean())))
            wave={w for v in wave for w in graph[v] if w in photos and w not in seen}
        # Only the source token also represents its downstream frontier in memory.
        out[i,loc[start]]=.5*(out[i,loc[start]]+sum(accum)/len(accum))
    return out

def attention_parts(source,donor,x,mask,ids,bias):
    """The two candidate rows share the original H14 key set and H14 value vectors."""
    q=donor.self.transpose_for_scores(donor.self.query(x[:,ids]))
    k=donor.self.transpose_for_scores(donor.self.key(x))
    v=source.self.transpose_for_scores(source.self.value(x))
    logits=(q@k.transpose(-1,-2))/math.sqrt(q.size(-1))+mask[:,:,ids,:]
    def apply(p):return (p.softmax(-1)@v).transpose(1,2).reshape(1,len(ids),768)
    return apply(logits), [apply(logits+b[None,None]) for b in bias]

def final_score(layer,sap,context,residual):
    hidden=layer.visn_self_att.output(context,residual)
    return suffix(layer,sap,hidden)

def suffix(layer,sap,hidden):
    return sap(layer.visn_output(layer.visn_inter(hidden),hidden)).squeeze(-1)
