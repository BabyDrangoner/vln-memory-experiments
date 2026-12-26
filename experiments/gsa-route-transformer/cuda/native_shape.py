"""Reuse frozen projection casts and CPU metadata, retaining encoder dimensions."""

import torch
from torch.nn import functional as F
import batch
from fork_plan import RECIPE
from panels import fill, gather, layout, panorama, storage


def cached_linear(layer):
    weight = layer.weight.detach().bfloat16()
    bias = None if layer.bias is None else layer.bias.detach().bfloat16()

    def apply(x):
        if (
            not torch.is_autocast_enabled()
            or torch.get_autocast_dtype("cuda") != torch.bfloat16
        ):
            raise RuntimeError("cached BF16 projections require the frozen BF16 path")
        return F.linear(x, weight, bias)

    return apply, (weight, bias)


def freeze_casts(model):
    if model.training or any(p.requires_grad for p in model.parameters()):
        raise ValueError("cannot cache trainable parameters")
    cache = {}
    for m in model.modules():
        if type(m) is torch.nn.Linear:
            m.forward, cache[m] = cached_linear(m)
    return cache


class Dynamic:
    def __init__(self, job, policy):
        from router_graph import RouterGraph

        self.router = RouterGraph(job, False) if policy else None
        self.job = job
        self.calls = 0
        self.panels = {}
        self.fallback = 0
        self.bank = None

    def features(self, states, photos, text, mask, history, slots, t, images=None):
        if self.bank is not None:
            self.bank.begin(slots, t)
        n = len(states)
        nodes = max(len(s.all) for s in states)
        v = max(len(s.ids) for s in states)
        a = max(len(s.acts) for s in states)
        width = max(len(s.local) for s in states)
        shapes = layout(n, nodes, a, width, v)
        shapes["mapping"] = ("f4", (n, nodes, t + 1, 16))
        host, cpu = storage(shapes, "cpu")
        device, b = storage(shapes, "cuda")
        self.calls += 1
        host.zero_()
        fill(cpu, states, photos, slots, t)
        device.copy_(host, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            if images is None:
                images = self.job.learner.images.index_select(0, b["photos"])
            y = gather(images, b["id"])
            pano, pm = panorama(
                self.job.model, F.dropout(y, p=RECIPE["dropout"], training=True), b
            )
            mean = (pano * pm[:, :, None]).sum(1) / pm.sum(1)[:, None]
            rows = b["rows"]
            history[rows, t, 0] = mean.float()
            history[rows, t, 1:width] = pano[:, : width - 1].float()
            glob = b["mapping"].flatten(2) @ history[rows, : t + 1].reshape(n, -1, 768)
            txt = text[rows]
            tm = mask[rows]
            g, local = batch.evaluate.encode_batch(
                self.job.model,
                txt,
                tm,
                glob,
                b["step"],
                b["pos"],
                b["gm"],
                b["dist"],
                b["visited"],
                F.pad(pano, (0, 0, 1, 0)),
                b["loc_pos"],
                b["vp"],
            )
        take = b["selected"]
        dist = gather(b["dist"], take).gather(2, take[:, None].expand(-1, a, -1))
        x = dict(
            text=txt.half().float(),
            tm=tm,
            g=gather(g, take).half().float(),
            l=local[:, :width].half().float(),
            gm=b["valid"],
            lm=b["lm"],
            d=b["d"],
            p=gather(b["pos"], take).half().float(),
            a=b["a"],
            dist=dist.half().float(),
        )
        return x

    def __call__(self, states, photos, text, mask, history, slots, t):
        x = self.features(states, photos, text, mask, history, slots, t)
        scores = self.router(x) if self.router else self.job.net(x)["f"]
        return x, scores.masked_fill(~x["gm"], -torch.inf)


def faithful(job, script=False, kv=False):
    """Use original FarStopTrial.advance, replacing only the frozen observations.

    The parent hands us the already retrieved raw panoramas. Each bench runs
    in its own process. Restore the feature hook immediately after the update.
    """
    from unittest.mock import patch

    dynamic = Dynamic(job, False)

    def features(model, states, raw, ctx, mask, history, slots, t, drop):
        if model is not job.model or drop != RECIPE["dropout"]:
            raise ValueError("unexpected feature path")
        if not dynamic.calls:
            cache = freeze_casts(model)
            if script:
                from frozen_layers import install, LanguageCache

                dynamic.bank = LanguageCache() if kv else None
                install(model, cache, dynamic.bank)
        return dynamic.features(
            states, [0] * len(states), ctx, mask, history, slots, t, raw
        )

    def advance():
        with patch.object(batch.features, "__wrapped__", features):
            return job.advance()

    return advance
