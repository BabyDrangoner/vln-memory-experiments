"""Retain the trained flip risk exactly. Learn a bounded, antisymmetric conditional update."""
import torch
from torch import nn
import torch.nn.functional as F
from value import Value

class Direction(nn.Module):
    def __init__(self):
        super().__init__()
        self.base=Value().requires_grad_(False).eval()
        # Independent of labels, number of candidates and their order.
        self.q=nn.Linear(12,32,bias=False)
        self.gain=nn.Linear(12,32,bias=True)
        self.direction=nn.Linear(32,1,bias=False)
        nn.init.zeros_(self.direction.weight)

    @torch.no_grad()
    def prefix(self,f):
        pred,spl=self.base(f,'off')
        h,_=self.base.rnn(self.base.step(f['preview']).flatten(0,1))
        return dict(f,h=h.unflatten(0,(-1,2)),pred=pred,base_spl=spl)

    def forward(self,f,mode='address',trace=False):
        if 'pred' not in f:f=self.prefix(f)
        assert mode in ('address','key','shuffle','nomem','mute','soft')
        h=f['h']
        v=F.layer_norm(f['values'],(32,)).unflatten(-1,(4,8)).transpose(2,3)
        q=self.q(h).unflatten(-1,(4,8)).transpose(2,3)
        sim=(q@v.transpose(-1,-2))/(8**.5)
        sim=sim+2.*f['aligned'].unsqueeze(2)
        if mode=='key':sim=sim+f['odds'].unsqueeze(3).clamp(-6.,6.)
        sim=sim.masked_fill(~f['exclusive'][:,:,None,None,:],-torch.inf)
        a=torch.cat([sim,torch.zeros_like(sim[...,:1])],-1).softmax(-1)[...,:-1]
        if mode=='shuffle':
            flat=v.transpose(2,3).flatten(1,2)
            v=flat.gather(1,f['rotation'][...,None,None].expand_as(flat)).reshape(-1,2,6,4,8).transpose(2,3)
        read=(a@v).transpose(2,3).flatten(-2)
        if mode=='nomem':read=torch.ones_like(read)
        if mode=='mute':read=torch.zeros_like(read)
        signal=self.direction(read*torch.tanh(self.gain(h))).squeeze(-1)
        route=(signal*f['mask']).sum(-1)/f['mask'].sum(-1)
        # Correct log odds inside A-only / B-only only. All other log probabilities stay fixed.
        offset=1.5*torch.tanh((route[:,1]-route[:,0])/1.5)
        p=f['pred']
        prior=p[:,2]-p[:,1]
        odds=prior+offset
        logflip=p[:,1:3].logsumexp(1)
        revised=logflip[:,None]+F.log_softmax(torch.stack([torch.zeros_like(odds),odds],1),1)
        pred=torch.cat([p[:,:1],revised,p[:,3:]],1)
        spl=f['base_spl']+logflip.exp()*((.5*odds).tanh()-(.5*prior).tanh())
        if trace:return pred,spl,a.mean(2)*f['mask'].unsqueeze(-1)
        return pred,spl
