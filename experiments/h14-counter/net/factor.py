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
