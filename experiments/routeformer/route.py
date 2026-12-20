"""Two equivariant route tokens, one progressively masked memory decoder."""
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence


def collate(rows, device):
    x = {k: torch.stack([r[k] for r in rows]).to(device)
         for k in ('geometry', 'relation', 'anchor', 'prior')}
    for k in ('memory', 'text'):
        x[k] = pad_sequence([r[k] for r in rows], batch_first=True).to(device, torch.float32)
    x['hop'] = pad_sequence([r['hop'].T for r in rows], batch_first=True,
                            padding_value=9).transpose(1, 2).to(device)
    length = torch.tensor([len(r['text']) for r in rows], device=device)
    x['pad'] = torch.arange(x['text'].shape[1], device=device)[None, :] >= length[:, None]
    return x


class RouteLayer(nn.Module):
    def __init__(self, dim, heads, radius):
        super().__init__()
        self.radius, self.heads = radius, heads
        self.norms = nn.ModuleList([nn.LayerNorm(dim) for _ in range(4)])
        self.lang, self.read, self.compare = (
            nn.MultiheadAttention(dim, heads, dropout=.1, batch_first=True) for _ in range(3))
        self.depth = nn.Embedding(5, heads)  # anchor, 1..3, no evidence
        self.null = nn.Parameter(torch.zeros(1, 1, dim))
        self.rel = nn.Sequential(nn.Linear(5, 32), nn.GELU(), nn.Linear(32, heads))
        self.ffn = nn.Sequential(nn.Linear(dim, dim*4), nn.GELU(), nn.Dropout(.1),
                                 nn.Linear(dim*4, dim))
        self.drop = nn.Dropout(.1)

    def forward(self, z, text, mem, x, mode):
        lang, read, compare, ff = self.norms
        z = z + self.drop(self.lang(lang(z), text, text, key_padding_mask=x['pad'],
                                    need_weights=False)[0])
        if mode != 'no_memory':
            bank = torch.cat([mem, self.null.expand(len(z), -1, -1)], dim=1)
            depth = F.pad(x['hop'], (0, 1), value=4)
            invalid = (depth > self.radius) & (depth != 4)
            bias = self.depth(depth.clamp_max(4)).masked_fill(invalid[..., None], -torch.inf)
            bias = bias.permute(0, 3, 1, 2).flatten(0, 1).contiguous()
            z = z + self.drop(self.read(read(z), bank, bank, attn_mask=bias,
                                        need_weights=False)[0])
        pair = None
        if mode != 'no_relation':
            offdiag = 1. - torch.eye(2, device=z.device)
            pair = self.rel(x['relation']).reshape(-1, 1, 1) * offdiag
        h = compare(z)
        z = z + self.drop(self.compare(h, h, h, attn_mask=pair, need_weights=False)[0])
        return z + self.drop(self.ffn(ff(z)))


class RouteFormer(nn.Module):
    def __init__(self, dim=256, heads=4):
        super().__init__()
        self.text = nn.Sequential(nn.LayerNorm(768), nn.Linear(768, dim))
        self.node = nn.Sequential(nn.LayerNorm(768), nn.Linear(768, dim))
        self.pose = nn.Sequential(nn.Linear(18, dim), nn.GELU(), nn.Linear(dim, dim))
        self.decoder = nn.ModuleList([RouteLayer(dim, heads, r) for r in (1, 2, 3)])
        self.norm = nn.LayerNorm(dim)
        self.outcome = nn.Sequential(nn.Linear(dim, 128), nn.GELU(), nn.Dropout(.1), nn.Linear(128, 2))
        self.discord = nn.Sequential(nn.Linear(dim, 64), nn.GELU(), nn.Linear(64, 1))
        self.prior_weight = nn.Parameter(torch.tensor(-.8))

    def forward(self, x, mode='full'):
        if mode not in ('full', 'no_memory', 'no_relation'):
            raise ValueError(mode)
        text, mem = self.text(x['text']), self.node(x['memory'])
        anchor = mem.gather(1, x['anchor'][..., None].expand(-1, -1, mem.size(-1)))
        z = anchor + text[:, :1] + self.pose(x['geometry'])
        for layer in self.decoder:
            z = layer(z, text, mem, x, mode)
        z = self.norm(z)
        sr, efficiency = self.outcome(z).unbind(-1)
        sr = sr + F.softplus(self.prior_weight)*x['prior']
        spl = sr.sigmoid()*efficiency.sigmoid()
        diff = self.discord((z[:, 0]-z[:, 1]).abs()).squeeze(-1)
        return dict(sr=sr, spl=spl, diff=diff, utility=sr.sigmoid() + .15*spl)
