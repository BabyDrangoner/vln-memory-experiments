"""Competing landmark attention with a native action prior and an explicit abstention gate."""
import math
import torch
from torch import nn
from torch.nn import functional as F

class CrossMemory(nn.Module):
    def __init__(self):
        super().__init__()
        self.query=nn.Linear(768,32,bias=False)
        self.key=nn.Linear(768,32,bias=False)
        self.value=nn.Linear(768,32,bias=False)
        self.write=nn.Linear(32,768,bias=False)
        self.bias=nn.Parameter(torch.tensor([.0,.25,.5,1.]))
        self.null=nn.Parameter(torch.ones(4))
        self.match=nn.Linear(768,4,bias=False)
        # The first slot is the actual candidate. Its role is distinct from downstream context.
        self.anchor=nn.Parameter(torch.tensor([1.5,1.5,.0,.0]))
        self.trust=nn.Parameter(torch.zeros(4))
        nn.init.zeros_(self.write.weight)

    def forward(self,x,features,mode='memory'):
        if mode=='off':return x,None
        mem=features['memory'].float()
        valid=features['valid'];prior=features['prior']
        assert x.ndim==3 and x.shape[1:]==(2,768) and valid.shape==prior.shape==mem.shape[:-1]
        if mode=='self':
            mem=x.unsqueeze(2);valid=valid[:,:,:1];prior=torch.zeros_like(prior[:,:,:1])
        elif mode=='swap':
            mem=mem.flip(1);valid=valid.flip(1);prior=prior.flip(1)
        elif mode=='no_bias':prior=torch.zeros_like(prior)
        else:assert mode in ('memory','shuffle','blind','ungated')
        # Remove shared scene/instruction directions. All reductions are invariant to exchanging the fork sides.
        query=x-.88*x.mean(1,keepdim=True)
        mask=valid.unsqueeze(-1)
        common=(mem*mask).sum((1,2),keepdim=True)/mask.sum((1,2),keepdim=True)
        q=self.query(F.layer_norm(query,(768,))).unflatten(-1,(4,8)).unsqueeze(3)
        slots=F.layer_norm(mem-common,(768,))
        k=self.key(slots).unflatten(-1,(4,8)).transpose(2,3)
        relevance=self.match(slots).transpose(2,3)
        if mode=='shuffle':
            # Rotate only the values across all valid slots in this fork; keys and spatial bias stay fixed.
            s=slots.flatten(1,2);mask=valid.flatten(1,2)
            indices=mask.long().cumsum(-1)-1
            n=mask.long().sum(-1,keepdim=True)
            rank=(indices+n//2)%n
            by_rank=torch.arange(mask.size(1),device=x.device)[None].expand_as(mask)
            positions=by_rank.masked_fill(~mask,mask.size(1)).sort(-1).values
            slots=torch.gather(s,1,positions.gather(1,rank).unsqueeze(-1).expand_as(s)).reshape_as(slots)
        v=self.value(slots).unflatten(-1,(4,8)).transpose(2,3)
        logits=relevance+2*F.cosine_similarity(q,k,dim=-1,eps=1.e-6)+self.bias[None,None,:,None]*prior[:,:,None]
        anchor=torch.arange(valid.size(2),device=x.device).eq(0)
        logits=logits+self.anchor[None,None,:,None]*anchor
        # Incorporate H14's own relative preference ONLY in retrieval, symmetrically for A and B.
        preference=features['original']-features['original'].mean(1,keepdim=True)
        if mode!='blind':
            logits=logits+preference[:,:,None,None]*(.5+self.trust.sigmoid())[None,None,:,None]
        logits=logits.masked_fill(~valid[:,:,None],-torch.inf)
        # Zero-valued null key is always selectable, including for single-photo neighborhoods.
        abstain=self.null[None,None,:,None].expand(*logits.shape[:-1],1)
        # Relevance is exactly the mean log odds of this slot versus the null slot.
        weights=torch.cat([logits,abstain],-1).softmax(-1)
        read=(weights[...,:-1,None]*v).sum(-2).flatten(-2)
        # Each head compares its best recalled match on both sides. Restrict the write
        # to disagreements that have support from independent attention heads.
        confidence=logits.amax(-1)
        evidence=confidence-confidence.flip(1)
        disagreement=evidence*preference.sign()[:,:,None]<0
        supported=disagreement.sum(2)>=3
        if mode=='ungated':enabled=torch.ones_like(supported)
        else:enabled=supported
        if self.training:
            # Hard forward, smooth surrogate for the gradients at the majority decision.
            soft=torch.sigmoid(-3.*(evidence*preference.sign()[:,:,None]).mean(2))
            enabled=enabled.float()+(soft-soft.detach())
        return x+self.write(read)*enabled[...,None],weights

def suffix(layer,sap,x):
    return sap(layer.visn_output(layer.visn_inter(x),x)).squeeze(-1)
def forward_pair(net,layer,sap,d,mode):
    # The H14 STOP row and all unrelated rows remain untouched, hence its original
    # glocal gate and the local contribution can be exactly reused.
    h,weights=net(d['x'],d,mode)
    return d['original']+d['w']*(suffix(layer,sap,h)-d['native']),weights
