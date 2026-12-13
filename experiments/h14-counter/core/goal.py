"""Infer where the instruction terminates, then optimize where to stand.

This module never has access to environment annotations, remaining distances,
episode identifiers or unobserved scene connectivity.
"""
from collections import defaultdict
import math
import networkx as nx
import numpy as np
import torch
from torch import nn

RADIUS=2.99999

def relative(x,largest,span=12.):
    return max(-1.,min(1.,(x-largest)/span))

def encode(graph, observed, origins, signals, robot, native, words):
    assert len(signals)==len(origins) and native in origins and robot in observed
    n=len(origins)
    dist_walk=nx.single_source_dijkstra_path_length(graph,robot,weight='weight')
    # Distances for scoring use only witnessed edges. Execution always uses directed edges.
    metric=graph.to_undirected(as_view=True)
    start=nx.single_source_dijkstra_path_length(metric,origins[0],weight='weight')
    center=nx.single_source_dijkstra_path_length(metric,native,weight='weight')
    last=nx.single_source_dijkstra_path_length(metric,origins[-1],weight='weight')
    hist=defaultdict(list)
    self_signal={}
    for t,(v,s) in enumerate(zip(origins,signals)):
        f,g,l=(dict(s[k]) for k in ('fused','glob','local'))
        stop=f[None]
        top=max(f.values())
        alternative=max((x for k,x in f.items() if k is not None),default=stop-20.)
        p=math.exp(stop-top)/sum(math.exp(x-top) for x in f.values())
        gmov=max((g[k] for k in f if k is not None),default=g[None]-20.)
        lmov=max((x for k,x in l.items() if k is not None),default=l[None]-20.)
        self_signal[v]=(t,stop-alternative,p,stop,g[None]-gmov,l[None]-lmov,s['w'],g[v])
        for k,x in f.items():
            if k is None:continue
            hist[k].append((t,x-top,g[k]-max(g[None],gmov),l.get(k,lmov-20.)-max(lmov,l[None]),x))
    # All current hypotheses are either queried poses or actual H14 action candidates.
    nodes=sorted((set(origins)|set(hist))&dist_walk.keys())
    ix=nodes.index(native)
    # A final stand may be another acquired viewpoint, even when never proposed by H14.
    actions=sorted(v for v in observed if v in dist_walk and center.get(v,1e9)<=8.)
    assert native in actions
    order={v:i for i,v in enumerate(nodes)}
    cover=np.zeros((len(actions),len(nodes)),np.float32)
    edges=np.eye(len(nodes),dtype=np.float32)
    for i,v in enumerate(actions):
        for u in nx.single_source_dijkstra_path_length(metric,v,cutoff=RADIUS,weight='weight'):
            if u in order: cover[i,order[u]]=1.
    x=[]
    for i,v in enumerate(nodes):
        for u in metric[v]:
            if u in order:edges[i,order[u]]=1.
        t,gap,p,stop,gstop,lstop,w,gself=self_signal.get(v,(-1,-24,0,-20,-10,-10,.5,-10))
        hs=hist.get(v,[]) or [(-1,-20,-15,-15,-10)]
        peak=max(hs,key=lambda z:z[1])
        h,fd,gd,ld,abs_f=hs[-1]
        values=[v in self_signal,v==native,v==origins[-1],v==origins[0],
                relative(gap,0,16),p, relative(stop,0,18),relative(gstop,0,10),
                relative(lstop,0,10),w,relative(gself,0,10),
                (t+1)/n,min(1,(n-t-1)/6),min(1,len(hs)/6),
                (h+1)/n,relative(fd,0),relative(gd,0),relative(ld,0),relative(abs_f,0),
                relative(peak[1],0),relative(peak[2],0),relative(peak[3],0),
                (peak[0]+1)/n,min(2,start[v]/10),min(2,center[v]/5),min(2,last[v]/5),
                min(2,words/40),n/15.,min(2,start[native]/10),min(2,start[origins[-1]]/10),
                self_signal[native][2],relative(self_signal[native][1],0,16),
                relative(self_signal[origins[-1]][1],0,16)]
        x.append(values)
    x=np.asarray(x,np.float32)
    edges/=edges.sum(1,keepdims=True)
    return dict(x=x,adj=edges,cover=cover,nodes=nodes,actions=actions,base=actions.index(native),anchor=ix,
                visited=np.array([v in origins for v in actions]),
                walk=np.array([dist_walk[v] for v in actions]),shift=np.array([center[v] for v in actions]),
                raw=np.array([self_signal.get(v,(0,-80))[1] for v in nodes],dtype=np.float64))

class GoalField(nn.Module):
    """Shared node encoder. A neighbor message and the instruction-wide state calibrate each node."""
    def __init__(self,width=32):
        super().__init__()
        self.enc=nn.Sequential(nn.Linear(33,width),nn.SiLU(),nn.Linear(width,width),nn.SiLU())
        self.head=nn.Sequential(nn.Linear(3*width,width),nn.SiLU(),nn.Linear(width,1))
    def forward(self,x,adj,mask):
        h=self.enc(x)
        other=torch.bmm(adj,h)
        context=(h*mask.unsqueeze(2)).sum(1,keepdim=True)/mask.sum(1)[:,None,None]
        scores=self.head(torch.cat([h,other,context.expand_as(h)],2)).squeeze(2)
        return scores.masked_fill(~mask,-1e4)

@torch.inference_mode()
def estimate(model,item):
    x=torch.from_numpy(item["x"])[None]
    graph=torch.from_numpy(item["adj"])[None]
    return model(x,graph,torch.ones(x.shape[:2],dtype=torch.bool))[0].numpy().astype(float)

def choose(item,raw,cfg):
    native=item["base"]
    if cfg["mode"]=="native":
        return native,0.
    z=(item["raw"] if cfg['mode']=='fixed' else raw)/cfg['temperature']
    weights=np.exp(z-z.max())
    weights/=weights.sum()
    if cfg['mode']=='point':
        w=dict(zip(item['nodes'],weights))
        score=np.asarray([w.get(v,0.) for v in item['actions']])
    else:
        score=item['cover']@weights
    if cfg['safe']:
        score[item['cover'][:,item['anchor']]<.5]=-np.inf
    if cfg.get('visited_only',False):score[~item['visited']]=-np.inf
    cost=np.maximum(0.,item['walk']-item['walk'][native])
    gain=score-score[native]-cfg['penalty']*cost
    best=max(range(len(gain)),key=lambda j:(round(float(gain[j]),8),j==native,-item['shift'][j],-item['walk'][j]))
    if gain[best]<=cfg['threshold']+1e-7:return native,0.
    return best,float(gain[best])
