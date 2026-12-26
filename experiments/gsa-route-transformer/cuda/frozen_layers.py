"""Native-size GR-DUET cross-modal layers for the pinned PyTorch 2.5 runtime.

Keep explicit autocast boundaries and the released (unfused) GELU expression.
The visual graph and local view encoder share the algorithm, never the weights.
Use a scripted loop to cut Python dispatch without freezing token lengths.
"""

from typing import List

import torch
from torch import Tensor
from torch.nn import functional as F


@torch.jit.script
def heads(x: Tensor, w: Tensor, b: Tensor):
    return F.linear(x, w, b).view(x.size(0), x.size(1), 12, 64).permute(0, 2, 1, 3)


@torch.jit.script
def attention(x: Tensor, context: Tensor, mask: Tensor, p: List[Tensor], offset: int):
    q = heads(x.to(torch.bfloat16), p[offset], p[offset + 1])
    k = heads(context, p[offset + 2], p[offset + 3])
    v = heads(context, p[offset + 4], p[offset + 5])
    scores = torch.matmul(q, k.transpose(-1, -2)) / 8.0 + mask
    prob = torch.softmax(scores, dim=-1)
    y = (
        torch.matmul(prob.to(torch.bfloat16), v)
        .permute(0, 2, 1, 3)
        .contiguous()
        .view(x.size(0), x.size(1), 768)
    )
    skip = F.linear(y, p[offset + 6], p[offset + 7]) + x
    return F.layer_norm(skip, [768], p[offset + 8], p[offset + 9], 1e-12)


@torch.jit.script
def layers(
    text: Tensor, tm: Tensor, x: Tensor, vm: Tensor, weights: List[List[Tensor]]
) -> Tensor:
    ctx = text.to(torch.bfloat16)
    for p in weights:
        cross = attention(x, ctx, tm, p, 0)
        mix = attention(cross, cross.to(torch.bfloat16), vm, p, 10)
        hidden = F.linear(mix.to(torch.bfloat16), p[20], p[21])
        y = hidden * 0.5 * (1.0 + torch.erf(hidden / 1.4142135623730951))
        y = F.linear(y, p[22], p[23])
        x = F.layer_norm(y + mix, [768], p[24], p[25], 1e-12)
    return x


def parameters(layer, cache):
    p = []

    def add(module):
        if isinstance(module, torch.nn.LayerNorm):
            if module.eps != 1e-12 or module.normalized_shape != (768,):
                raise ValueError("unexpected GR-DUET LayerNorm")
            p.extend([module.weight, module.bias])
        else:
            p.extend(cache[module])

    def block(att, out):
        if att.num_attention_heads != 12 or att.attention_head_size != 64:
            raise ValueError("unexpected attention shape")
        for m in (att.query, att.key, att.value, out.dense, out.LayerNorm):
            add(m)

    block(layer.visual_attention.att, layer.visual_attention.output)
    block(layer.visn_self_att.self, layer.visn_self_att.output)
    if layer.visn_inter.intermediate_act_fn.__name__ != "gelu":
        raise ValueError("unexpected frozen activation")
    add(layer.visn_inter.dense)
    add(layer.visn_output.dense)
    add(layer.visn_output.LayerNorm)
    return p


def install(model, cache):
    from utils.ops import extend_neg_masks

    def encode(module):
        weights = [parameters(layer, cache) for layer in module.x_layers]

        def forward(txt_embeds, txt_masks, img_embeds, img_masks, graph_sprels=None):
            if (
                txt_embeds.shape[:2] != txt_masks.shape
                or img_embeds.shape[:2] != img_masks.shape
            ):
                raise ValueError("unexpected prompt or mask")
            tm = extend_neg_masks(txt_masks)
            vm = extend_neg_masks(img_masks)
            if graph_sprels is not None:
                vm = vm + graph_sprels
            # In the pinned build, the optimizing JIT rewrites this BF16 path
            # after its first invocation. Preserve eager operation ordering.
            with (
                torch.autocast("cuda", enabled=False),
                torch.jit.optimized_execution(False),
            ):
                return layers(txt_embeds, tm, img_embeds, vm, weights)

        return forward

    for branch in (model.global_encoder, model.local_encoder):
        branch.encoder.forward = encode(branch.encoder)
