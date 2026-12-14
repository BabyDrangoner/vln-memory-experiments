"""Read-only sensor for the source of each fused action score, before visited-node masking."""
import math
from contextlib import contextmanager
import torch


@contextmanager
def capture(expert):
    rows=[]
    model=expert.model
    original=model.forward_navigation_per_step
    assert 'forward_navigation_per_step' not in vars(model)
    def forward(*args):
        out=original(*args)
        expert.current_nav_args=args
        expert.current_nav_output=out
        # Preserve unmasked global scores using the same trained scalar head.
        w=torch.sigmoid(model.sap_fuse_linear(torch.cat([out['gmap_embeds'][:,0],out['vp_embeds'][:,0]],1)))
        glob=model.global_sap_head(out['gmap_embeds']).squeeze(2)*w
        def extract(keys, tensor):
            return [[k,float(v)] for k,v in zip(keys,tensor[0].tolist()) if math.isfinite(v)]
        rows.append(dict(fused=extract(args[8][0],out['fused_logits']),
                         glob=extract(args[8][0],glob),local=extract(args[14][0],out['local_logits']),
                         w=float(w.item())))
        return out
    model.forward_navigation_per_step=forward
    try:
        yield rows
    finally:
        del model.forward_navigation_per_step
        expert.current_nav_args=None
        expert.current_nav_output=None
