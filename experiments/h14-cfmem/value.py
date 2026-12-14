"""Step-wise landmark retrieval, followed by paired route comparison."""
import math
import torch
from torch import nn
from paired import ForkNet,HORIZON

class Value(ForkNet):
    def __init__(self):
        super().__init__('factored')
        # Preserve the historical init, minibatch and dropout sequence in all arms.
        with torch.random.fork_rng(devices=[]):
            self.read_query=nn.Linear(12,32,bias=False)
            self.residual=nn.Linear(32,12,bias=False)
            nn.init.zeros_(self.residual.weight)

    def retrieve(self,h,f,mode):
        v=f['values'].unflatten(-1,(4,8)).transpose(2,3)
        q=self.read_query(h).unflatten(-1,(4,8)).transpose(2,3)
        score=q@v.transpose(-1,-2)/math.sqrt(8)
        if mode!='nokey':
            score=score+f['odds'].clamp(-6,6).unsqueeze(3)
        if mode!='noalign':
            score=score+2.*f['aligned'].unsqueeze(2)
        valid=f['valid'] if mode=='all' else f['exclusive']
        score=score.masked_fill(~valid[:,:,None,None,:],-torch.inf)
        # Reserve a null with score zero. No exclusive photos means an exact zero update.
        attn=torch.cat([score,torch.zeros_like(score[...,:1])],-1).softmax(-1)[...,:-1]
        if mode=='shuffle':
            # Corrupt only the payload after addressing. Equal views always get equal replacements.
            flat=f['values'].flatten(1,2)
            shuffled=flat.gather(1,f['rotation'][...,None].expand_as(flat)).reshape_as(f['values'])
            v=shuffled.unflatten(-1,(4,8)).transpose(2,3)
        write=(attn@v).transpose(2,3).flatten(-2)
        m=f['mask'].unsqueeze(-1)
        return h+self.residual(write)*m,attn.mean(2)*m

    def forward(self,f,mode='exclusive',trace=False):
        assert mode in ('off','unlinked','all','exclusive','noalign','nokey','shuffle')
        x,mask,match,side,context=[f[k] for k in ('preview','mask','match','side','context')]
        if mode in ('off','unlinked'):
            self.kind='factored' if mode=='off' else mode
            return super().forward(x,mask,match,side,context)
        self.kind='factored'
        h,_=self.rnn(self.step(x).flatten(0,1))
        h,attention=self.retrieve(h.view(len(x),2,HORIZON,-1),f,mode)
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
        return (logits,spl,attention) if trace else (logits,spl)
