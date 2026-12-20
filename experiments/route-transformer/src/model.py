"""A route query for every legal action, including STOP. No SAP logits as inputs."""
import torch
from torch import nn

D = 192
HEADS = 4


class RouteBlock(nn.Module):
    """Language or local cross-attention, comparison between routes, then an FFN."""
    def __init__(self):
        super().__init__()
        self.norm = nn.ModuleList([nn.LayerNorm(D) for _ in range(3)])
        self.read = nn.MultiheadAttention(D, HEADS, batch_first=True)
        self.compare = nn.MultiheadAttention(D, HEADS, batch_first=True)
        self.ff = nn.Sequential(nn.Linear(D, D*2), nn.GELU(), nn.Linear(D*2, D))
        self.scale = nn.Parameter(torch.full((3,D), 0.1))

    def forward(self, z, bank, valid, bank_valid, link=None, distance=None):
        # Positive biases on aligned actions and negative biases with graph distance.
        bias = z.new_zeros((len(z),z.shape[1],bank.shape[1]))
        if link is not None:
            bias = bias + 2.0 * link.to(z.dtype)
        cross = bias.masked_fill(~bank_valid[:,None,:], -torch.inf)
        ctx = self.read(self.norm[0](z), bank, bank, need_weights=False,
                        attn_mask=cross.repeat_interleave(HEADS,0))[0]
        z = z + ctx * self.scale[0]
        q = self.norm[1](z)
        prior = q.new_zeros((len(q),q.shape[1],q.shape[1]))
        if distance is not None:
            prior = prior - distance.to(q.dtype).clamp_max(30) / 12
        prior = prior.masked_fill(~valid[:,None,:], -torch.inf)
        mix = self.compare(q,q,q,attn_mask=prior.repeat_interleave(HEADS,0),need_weights=False)[0]
        z = z + mix * self.scale[1]
        return z + self.ff(self.norm[2](z)) * self.scale[2]


def projection():
    return nn.Sequential(nn.LayerNorm(768),nn.Linear(768,D),nn.GELU(),nn.LayerNorm(D))


class Router(nn.Module):
    """Global and local tokens are auxiliary training targets until the joint policy takes over."""
    def __init__(self):
        super().__init__()
        self.text = nn.Sequential(nn.LayerNorm(768), nn.Linear(768,D))
        self.global_token = projection()
        self.geometry = nn.Linear(9,D)
        self.global_block = RouteBlock()
        self.g_read = nn.Linear(D,1)
        self.local_token = projection()
        self.local_block = RouteBlock()
        self.l_read = nn.Linear(D,1)
        self.action_block = RouteBlock()
        self.action_embed = nn.Sequential(nn.Linear(2*D+2,D),nn.GELU(),nn.LayerNorm(D))
        # One scalar per route. The learned skip projection is initialized at
        # transfer time, and does not call either auxiliary scoring layer.
        self.policy = nn.Linear(3*D,1)

    def configure(self, stage, initialize=True):
        active = {1:('text','global_token','geometry','global_block','g_read'),
                  2:('local_token','local_block','l_read'),
                  3:('text','global_token','geometry','global_block','local_token','local_block',
                     'action_block','action_embed','policy')}[stage]
        for name,module in self.named_children():
            module.requires_grad_(name in active)
        if stage==3 and initialize:
            with torch.no_grad():
                self.policy.weight.zero_()
                self.policy.weight[:,:D].copy_(.5*self.g_read.weight)
                self.policy.weight[:,D:2*D].copy_(.5*self.l_read.weight)
                self.policy.bias.copy_(.5*(self.g_read.bias+self.l_read.bias))

    def forward(self, x, stage=3):
        assert stage in (1,2,3)
        lang = self.text(x['text'])
        direct = (x['d']>=0).to(x['p'].dtype)
        counts = x['a'].sum(-1).to(x['p'].dtype)
        attrs = torch.stack((direct,counts),-1)
        route = self.global_token(x['g']) + .15*self.geometry(torch.cat((x['p'],attrs),-1))
        route = self.global_block(route,lang,x['gm'],x['tm'],distance=x['dist'])
        if stage==1:
            return {'g': self.g_read(route).squeeze(-1)}
        local = self.local_block(self.local_token(x['l']),lang,x['lm'],x['tm'])
        if stage==2:
            return {'g':self.g_read(route).squeeze(-1),'l':self.l_read(local).squeeze(-1)}
        evidence = torch.bmm(x['a'].to(local.dtype),local)
        aligned = torch.cat((route,evidence),-1)
        actions = self.action_embed(torch.cat((aligned,attrs),-1))
        actions = self.action_block(actions,local,x['gm'],x['lm'],x['a'],x['dist'])
        return {'f':self.policy(torch.cat((aligned,actions),-1)).squeeze(-1)}

    def deployment_state(self,stage):
        ignore = {1:('l_read.','local_token.','local_block.','action_block.','action_embed.','policy.'),
                  2:('action_block.','action_embed.','policy.'),3:('g_read.','l_read.')}[stage]
        return {k:v for k,v in self.state_dict().items() if not k.startswith(ignore)}
