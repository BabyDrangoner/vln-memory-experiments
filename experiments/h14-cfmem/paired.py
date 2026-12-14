"""Symmetric action comparison using only photographed nodes and their conditional futures."""
import math
import numpy as np
import torch
from torch import nn

HORIZON=7
def squash(x,scale=6.):
    return math.tanh(x/scale)

def confidence(values):
    best=max(values,key=values.get)
    m=values[best]
    p={k:math.exp(v-m) for k,v in values.items()}
    denom=sum(p.values())
    p={k:v/denom for k,v in p.items()}
    return best,p

def angle(x,y):
    return sum(a*b for a,b in zip(x,y))/max(1.e-7,math.hypot(*x)*math.hypot(*y))

def delta(a,b):
    return [y-x for x,y in zip(a,b)]

def inputs(f,bank,prefix,observed,futures,words):
    """bank: photo position and neighbors frozen at the fork. futures: censored node/score pairs."""
    root=f['origin'];u,v=f['a'],f['b']
    one,two=f['first_path'],f['second_path']
    assert len(prefix)==len(observed)==f['t']+1 and observed[-1]==root
    pos=lambda x:bank[x][0]
    neighbors=lambda x:set(bank[x][1])
    d=lambda a,b:math.dist(pos(a),pos(b))
    vec=lambda a,b:delta(pos(a),pos(b))
    raw,glob,loc=[dict(prefix[-1][k]) for k in ('fused','glob','local')]
    _,p=confidence(raw)
    previous=set(observed)
    a,b=neighbors(u)-{root,u,v},neighbors(v)-{root,u,v}
    shared=a&b
    overlap=len(shared)/max(1,len(a|b))
    cos=angle(vec(root,one[0]),vec(root,two[0]))
    adjacent=float(v in neighbors(u) or u in neighbors(v))
    starts=[u,v];paths=[one,two]
    assert all(lst and len(lst)<=HORIZON and lst[0][0]==x and all(k in bank for k,s in lst)
               for lst,x in zip(futures,starts))
    targets=[set(k for k,s in steps) for steps in futures]
    coincide=targets[0]&targets[1]
    context=[cos,adjacent,float(bool(shared)),overlap,len(coincide)/len(targets[0]|targets[1]),
             float(bool(coincide)),d(u,v)/8.,len(prefix)/15.,words/60.,p[None],
             squash(raw[None]-max(raw.values())),prefix[-1]['w'],abs(squash(raw[u]-raw[v],2)),
             float(max(loc,key=loc.get)!=max(raw,key=raw.get)),len(previous)/15.]
    sides=[];seq=[];alignment=np.zeros((2,HORIZON,HORIZON),np.float32)
    for i in range(2):
        x,y=starts[i],starts[1-i];xp,yp=paths[i],paths[1-i];h=xp[0];other=yp[0]
        history=[dict(s['fused']) for s in prefix]
        old=[z[x]-max(z.values()) for z in history if x in z]
        assert h in loc and other in loc
        steps=futures[i]; nodes=[k for k,s in steps]
        opp=[k for k,s in futures[1-i]]
        version=[]
        margins=[];probs=[];stop_evidence=[];returns=[]
        stopped=False;blocked=False
        for j,(node,s) in enumerate(steps):
            assert node not in previous
            values,g,l=(dict(s[k]) for k in ('fused','glob','local'))
            move,prob=confidence(values)
            terminal=move is None or len(prefix)+j==14
            if terminal:assert j==len(steps)-1
            peak=values[move]
            runner=max((z for k,z in values.items() if k!=move),default=peak-24)
            gap=peak-runner
            stay=values[None]-max((z for k,z in values.items() if k is not None),default=values[None]-24)
            rival=prob.get(y,0.)
            near={k for k in neighbors(node) if k not in previous}
            native_neighbor=move in near
            known=move in bank
            future_join=node in opp
            if future_join:alignment[i,j,opp.index(node)]=1.
            back=sum(prob.get(q,0.) for q in (neighbors(y)-neighbors(x)-previous)|{y} if q!=x)
            entropy=-sum(q*math.log(max(q,1e-12)) for q in prob.values())
            terminal_w=prob[None]
            margins.append(gap);probs.append(prob[move]);stop_evidence.append(terminal_w);returns.append(rival)
            version.append([squash(gap),prob[move],terminal_w,squash(stay),squash(entropy,1),
                         rival,back,s['w'],float(move==y),float(native_neighbor),float(terminal),
                         float(known),float(future_join),float(y in nodes[:j+1]),
                         squash(g[None]-max(g.values())),squash(l[None]-max(l.values())),
                         float(max(l,key=l.get)==move),d(root,node)/10.,d(x,node)/10.,
                         d(y,node)/10.,len(near)/12.,j/HORIZON])
            if j+1<len(steps):assert move==steps[j+1][0] and not terminal
            stopped=terminal;blocked=not terminal and not known
        last=nodes[-1]
        lateral=angle(vec(observed[-2],root),vec(root,h)) if len(observed)>1 else 0.
        sides.append([squash(raw[x]-raw[y],2),squash(glob[x]-glob[y],2),
                      squash(loc[h]-loc[other],2),p[x],squash(raw[x]-raw[None]),
                      float(len(xp)==1),len(xp)/6.,len(old)/10.,squash(max(old)),squash(sum(old)/len(old)),
                      lateral,d(root,x)/7.,vec(root,x)[-1]/4.,len(neighbors(x))/12.,
                      len(steps)/HORIZON,float(stopped),float(blocked),float(y in nodes),
                      float(last in opp),d(last,observed[0])/15.,d(last,root)/10.,
                      min(probs),sum(probs)/len(probs),probs[-1],squash(min(margins)),squash(margins[-1]),
                      max(stop_evidence),stop_evidence[-1],max(returns),float(last==opp[-1])])
        seq.append(version)
    x=np.zeros((2,HORIZON,22),np.float32)
    valid=np.zeros((2,HORIZON),bool)
    for i,part in enumerate(seq):
        x[i,:len(part)]=part;valid[i,:len(part)]=True
    return x,valid,alignment,np.asarray(sides,np.float32),np.asarray(context,np.float32)

class ForkNet(nn.Module):
    """Equivariant branch encoder and pair outcome model. Classes: neither, A only, B only, both."""
    def __init__(self,kind='paired'):
        super().__init__()
        self.kind=kind
        self.encode=nn.Sequential(nn.Linear(22,16),nn.SiLU())
        self.recurrent=nn.GRU(16,16,batch_first=True)
        self.exchange=nn.Sequential(nn.Linear(16*3+1,16),nn.SiLU())
        self.summarize=nn.Sequential(nn.Linear(16*2+30+15,24),nn.SiLU(),nn.Dropout(.15))
        self.compare=nn.Sequential(nn.Linear(24*3,24),nn.SiLU(),nn.Linear(24,4))

    def forward(self,x,mask,match,side,context):
        b=x.shape[0]
        if self.kind=='root':
            x=torch.zeros_like(x);side=side.clone();side[:,:,14:]=0
            context=context.clone();context[:,4:6]=0
            mask=torch.ones_like(mask);match=torch.zeros_like(match)
        if self.kind=='independent':
            # Remove explicit and learned cross-trajectory correspondence together.
            x=x.clone();x[:,:,:,12]=0
            context=context.clone();context[:,4:6]=0
            side=side.clone();side[:,:,[18,29]]=0
        h,_=self.recurrent(self.encode(x).flatten(0,1))
        h=h.reshape(b,2,HORIZON,-1)
        m=match@h.flip(1)
        if self.kind!='paired':
            m=torch.zeros_like(m);match=torch.zeros_like(match)
        e=self.exchange(torch.cat((h,m,h-m,match.sum(3,keepdim=True)),dim=-1))
        pooled=(e*mask[...,None]).sum(2)/mask.sum(2,keepdim=True)
        last=(mask.sum(2)-1)[:,:,None,None].expand(-1,-1,1,h.size(-1))
        end=h.gather(2,last).squeeze(2)
        z=self.summarize(torch.cat((pooled,end,side,context[:,None].expand(-1,2,-1)),dim=-1))
        rival=z.flip(1) if self.kind=='paired' else torch.zeros_like(z)
        out=self.compare(torch.cat([z,rival,z-rival],2))
        logits=torch.stack([out[:,:,0].mean(1),out[:,0,1],out[:,1,1],out[:,:,2].mean(1)],1)
        spl_delta=torch.tanh(out[:,1,3]-out[:,0,3])
        return logits,spl_delta

def tensors(data,device):
    return tuple(torch.as_tensor(np.stack(group),device=device) for group in zip(*data))

# This file is concatenated to paired.py by assemble.py to make a self-contained frozen module.
# It uses the same horizons, input API and interchangeable branch coordinates.
BaseNet=ForkNet
base_inputs=inputs

def inputs(f,bank,prefix,observed,futures,words):
    base=base_inputs(f,bank,prefix,observed,futures,words)
    extra=[]
    root=f['origin']
    def dist(u,v):
        return math.dist(bank[u][0],bank[v][0])
    for i,seq in enumerate(futures):
        other=futures[1-i]
        end=seq[-1][0];alt=other[-1][0]
        # Cross-support: does a separate imagined trajectory also propose this endpoint?
        def support(nodes,v):
            peaks=[];distributed=[]
            for _,s in nodes:
                scores=dict(s['fused']);_,q=confidence(scores)
                peaks.append(q.get(v,0.))
                distributed.append(sum(p for k,p in q.items() if k in bank and dist(k,v)<3.))
            return (max(peaks),max(distributed))
        w=seq[-1][1]
        stop=[]
        for key in ('glob','local'):
            d=dict(w[key])
            stop.append(confidence(d)[1][None])
        direct=dist(root,end)
        rollout=sum(dist(u,v) for u,v in zip([root]+[x for x,_ in seq],[x for x,_ in seq]))
        extra.append([*support(other,end),*support(seq,end),*stop,
                      float(alt in bank[end][1]),min(2.,dist(end,alt)/6.),
                      min(2.,rollout/12.),direct/max(.01,rollout),
                      float(alt in [k for k,_ in seq]),float(end in [k for k,_ in other])])
    return (*base[:3],np.concatenate((base[3],np.array(extra,dtype=np.float32)),1),base[4])

class ForkNet(nn.Module):
    """Separate the risk of changing the outcome from the direction of a beneficial switch."""
    def __init__(self,kind='factored'):
        super().__init__()
        assert kind in ('factored','unlinked','flat','root')
        self.kind=kind
        self.step=nn.Sequential(nn.Linear(22,12),nn.SiLU())
        self.rnn=nn.GRU(12,12,batch_first=True)
        self.align=nn.Sequential(nn.Linear(37,12),nn.SiLU())
        self.arm=nn.Sequential(nn.Linear(42+24+15,24),nn.SiLU(),nn.Dropout(.2))
        # The unordered head cannot see which branch is listed first.
        self.outcome=nn.Sequential(nn.Linear(48+15,24),nn.SiLU(),nn.Linear(24,3))
        self.direction=nn.Sequential(nn.Linear(72,16),nn.SiLU(),nn.Linear(16,2))
        self.prior=nn.Parameter(torch.tensor(-.6))

    def forward(self,x,mask,match,side,context):
        n=len(x)
        if self.kind=='root':
            x=torch.zeros_like(x);mask=torch.ones_like(mask);match=torch.zeros_like(match)
            context=context.clone();context[:,4:6]=0
            side=side.clone();side[:,:,14:]=0
        if self.kind=='unlinked':
            match=torch.zeros_like(match);x=x.clone();x[:,:,:,12]=0
            side=side.clone();side[:,:,[18,29,30,31,36,37,40,41]]=0
            context=context.clone();context[:,4:6]=0
        h,_=self.rnn(self.step(x).flatten(0,1))
        h=h.view(n,2,HORIZON,-1)
        other=match@h.flip(1)
        linked=self.align(torch.cat([h,other,h-other,match.sum(3,keepdim=True)],3))
        avg=(linked*mask.unsqueeze(3)).sum(2)/mask.sum(2,keepdim=True)
        end=h.gather(2,(mask.sum(2)-1)[:,:,None,None].expand(-1,-1,1,h.size(3))).squeeze(2)
        z=self.arm(torch.cat([avg,end,side,context[:,None].expand(-1,2,-1)],2))
        states=self.outcome(torch.cat([z.mean(1),(z[:,0]-z[:,1]).abs(),context],1))
        rival=z.flip(1)
        d=self.direction(torch.cat([z,rival,z-rival],2))
        # H14's raw log-odds provide a learned positive prior. All residuals reverse under swap.
        gap=2*torch.atanh(side[:,0,0].clamp(-.999,.999))
        strength=torch.nn.functional.softplus(self.prior)
        advantage=d[:,0,0]-d[:,1,0]+strength*gap
        win=torch.stack([advantage,-advantage],1)*.5
        if self.kind=='flat':
            logits=torch.cat([states[:,:1],states[:,1:2]+win,states[:,2:]],1)
            spl=torch.tanh(d[:,1,1]-d[:,0,1])
        else:
            # P(A only) + P(B only) equals P(unequal), even at extreme directional odds.
            mass=states.log_softmax(1)
            logits=torch.cat([mass[:,:1],mass[:,1:2]+win.log_softmax(1),mass[:,2:]],1)
            # Only the unequal term can contribute +/-1. Joint successes can save distance.
            spl=mass[:,1].exp()*(-.5*advantage).tanh()+mass[:,2].exp()*(d[:,1,1]-d[:,0,1]).tanh()
        return logits,spl
