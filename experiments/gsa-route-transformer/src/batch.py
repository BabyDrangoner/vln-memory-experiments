"""Batch the GR-DUET observations used by Route Transformer. Supervision never enters the encoder."""
import math, random, pickle, numpy as np, torch
from pathlib import Path
from planner import ANGLE, R, angle
import evaluate
import torch.nn.functional as F
ROOT=Path(__file__).resolve().parents[1]

class State:
    def __init__(self,graph_type,scan,start,heading):
        self.scan=scan
        self.g=graph_type(start)
        self.v=start
        self.view=12+int(math.floor(heading/R+0.5))%12
        self.links={}
        self.vis={}
        self.bearings={}
    def enter(self,photo,t):
        v=self.v
        pos,adj=photo
        g=self.g
        g.node_step_ids[v]=t+1
        g.node_positions[v]=pos
        self.vis[v]=t
        self.bearings[v]=[]
        idx=[]
        for j,(u,pt,xyz,h,e) in enumerate(adj):
            self.links[v,u]=pt
            g.node_positions[u]=xyz
            g.graph.add_edge(v,u,math.dist(pos,xyz))
            if u not in self.vis:self.bearings.setdefault(u,[]).append((t,j+1))
            idx.append(pt)
        g.graph.update(v)
        self.adj=adj
        self.ids=idx+[k for k in range(36) if k not in idx]
        seen=[];free=[]
        for node in g.node_positions:
            (seen if node in self.vis else free).append(node)
        self.seen=seen
        self.acts=[None]+free
        self.all=[None]+seen+free
        self.local=[None]+[a[0] for a in adj]
    def move(self,target):
        path=self.g.graph.path(self.v,target)
        assert path and path[-1]==target
        prev=path[-2] if len(path)>1 else self.v
        self.v=target;self.view=self.links[prev,target]
    def target(self,dists,ref,teacher,t):
        if self.v==ref[-1] or len(self.acts)==1:return 0
        if teacher:
            assert self.v==ref[t]
            return self.acts.index(ref[t+1])
        ds=dists[self.scan]; here=ds[self.v]; dest=ref[-1]
        cost=[here[a]+ds[a][dest] for a in self.acts[1:]]
        low=min(cost)
        return random.choice([i+1 for i,c in enumerate(cost) if c==low])
    def fill(self,slot,b):
        i=slot;view=self.view
        heading,elev=(view%12)*R,(view//12-1)*R
        n=len(self.adj);m=len(self.ids)
        b['id'][i,:m]=self.ids
        b['nav'][i,:n]=1
        xyz=b['loc'][i]
        for j,(_,_,_,h,e) in enumerate(self.adj):
            xyz[j,:4]=angle(h-heading,e-elev)
        xyz[n:m,:4]=ANGLE[view][self.ids[n:]]
        xyz[:m,4:]=1
        sz=len(self.all)
        g=self.g
        b['step'][i,:sz]=[g.node_step_ids.get(v,0) for v in self.all]
        pos=g.get_pos_fts(self.v,self.all,heading,elev)
        b['pos'][i,:sz]=pos
        b['gm'][i,:sz]=True
        b['visited'][i,1:1+len(self.seen)]=True
        b['lm'][i,:n+1]=True
        b['vp'][i,:m+1]=True
        idx={v:j for j,v in enumerate(self.all)}
        b['loc_pos'][i,:m+1,:7]=pos[idx[g.start_vp]]
        b['loc_pos'][i,1:1+n,7:]=pos[[idx[k] for k in self.local[1:]]]
        b['dist'][i,1:sz,1:sz]=[[g.graph.distance(u,v) for v in self.all[1:]] for u in self.all[1:]]
        for k in self.seen:
            b['mapping'][i,idx[k],self.vis[k],0]=1.
        for k in self.acts[1:]:
            lst=self.bearings[k]
            for t,j in lst:
                b['mapping'][i,idx[k],t,j]=1./len(lst)
        direct={v:j for j,v in enumerate(self.local)}
        back=[k for k,v in enumerate(self.local) if v in self.vis]
        for j,v in enumerate(self.acts):
            b['selected'][i,j]=idx[v]
            b['valid'][i,j]=True
            if v in direct:
                b['d'][i,j]=direct[v];b['a'][i,j,direct[v]]=True
            elif back:
                b['a'][i,j,back]=True

def asgpu(a):
    return torch.from_numpy(a).to('cuda',non_blocking=True)

@torch.no_grad()
def text_emb(model,tokens):
    length=max(map(len,tokens))
    ids=np.zeros((len(tokens),length),dtype=np.int64)
    tm=np.zeros_like(ids,dtype=bool)
    for i,item in enumerate(tokens):
        ids[i,:len(item)]=item;tm[i,:len(item)]=True
    tm=asgpu(tm)
    return model.forward_text(asgpu(ids),tm),tm

@torch.no_grad()
def features(model,states,raw,ctx,mask,history,slot,t,drop):
    n=len(states)
    N=max(len(s.all) for s in states);A=max(len(s.acts) for s in states)
    L=max(len(s.local) for s in states)
    W=max(len(s.ids) for s in states)
    hdim=history.size(2)
    z=np.zeros
    b=dict(id=z((n,W),np.int64),nav=z((n,W),np.int64),loc=z((n,W,7),np.float32),
           step=z((n,N),np.int64),pos=z((n,N,7),np.float32),gm=z((n,N),bool),
           visited=z((n,N),bool),lm=z((n,L),bool),vp=z((n,W+1),bool),
           loc_pos=z((n,W+1,14),np.float32),dist=z((n,N,N),np.float32),
           mapping=z((n,N,t+1,hdim),np.float32),selected=z((n,A),np.int64),
           valid=z((n,A),bool),d=np.full((n,A),-1,np.int64),a=z((n,A,L),bool))
    for i,s in enumerate(states):s.fill(i,b)
    x={k:asgpu(v) for k,v in b.items()}
    rows=asgpu(np.asarray(slot,np.int64))
    y=raw.gather(1,x['id'].unsqueeze(-1).expand(-1,-1,512))
    a=F.dropout(y,p=drop,training=bool(drop))
    pano,pm=model.forward_panorama_per_step(a,None,x['loc'],x['nav'],x['vp'].sum(1)-1,None)
    mean=(pano*pm[:,:,None]).sum(1)/pm.sum(1)[:,None]
    history[rows,t,0]=mean.float()
    history[rows,t,1:L]=pano[:,:L-1].float()
    glob=x['mapping'].view(n,N,-1)@history[rows,:t+1].reshape(n,-1,768)
    local=F.pad(pano,(0,0,1,0))
    txt=ctx[rows];tm=mask[rows]
    g,l=evaluate.encode_batch(model,txt,tm,glob,x['step'],x['pos'],x['gm'],x['dist'],x['visited'],local,x['loc_pos'],x['vp'])
    take=x['selected']
    def compact(a):return a.gather(1,take[:,:,None].expand(-1,-1,a.size(-1)))
    dist=compact(x['dist']).gather(2,take[:,None].expand(-1,A,-1))
    return dict(text=txt.half().float(),tm=tm,g=compact(g).half().float(),l=l[:,:L].half().float(),gm=x['valid'],lm=x['lm'],d=x['d'],p=compact(x['pos']).half().float(),a=x['a'],dist=dist.half().float())

def stack_batches(seq):
    # One differentiable forward for the whole rollout. Attention is independent across examples.
    d={}
    for key in seq[0]:
        a=[b[key] for b in seq]
        sh=[max(t.shape[i] for t in a) for i in range(1,a[0].ndim)]
        pads=[[v for i in reversed(range(len(sh))) for v in (0,sh[i]-t.shape[i+1])] for t in a]
        d[key]=torch.cat([F.pad(t,pad,value=-1 if key=='d' else 0) if any(pad) else t for t,pad in zip(a,pads)])
    return d
