"""Fixed-capacity MPS input panels for the existing GR-DUET and Route Transformer."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

# Unit sizes, never caps. Teacher labels retain the original compact action indices.
UNITS = dict(hybrid_rows=2, text=80, panorama=40, graph=32, actions=24, local=16)


def bucket(size, key):
    width = UNITS[key]
    return ((size + width - 1) // width) * width


def buffers(states, batch_size, horizon, history_width):
    live = len(states)
    nodes = bucket(max(len(s.all) for s in states), "graph")
    actions = max(len(s.acts) for s in states)
    local = max(len(s.local) for s in states)
    views = max(len(s.ids) for s in states)
    if local > history_width:
        raise ValueError("panorama exceeds the training history width")
    a, local_width, w = (
        bucket(actions, "actions"),
        bucket(local, "local"),
        bucket(views, "panorama"),
    )
    n = batch_size
    z = np.zeros
    buf = dict(
        id=z((live, views), np.int64),
        nav=z((n, w), np.int64),
        loc=z((n, w, 7), np.float32),
        step=z((n, nodes), np.int64),
        pos=z((n, nodes, 7), np.float32),
        gm=z((n, nodes), bool),
        visited=z((n, nodes), bool),
        lm=z((n, local_width), bool),
        vp=z((n, w + 1), bool),
        loc_pos=z((n, w + 1, 14), np.float32),
        dist=z((n, nodes, nodes), np.float32),
        mapping=z((n, nodes, horizon, history_width), np.float32),
        selected=z((n, a), np.int64),
        valid=z((n, a), bool),
        d=np.full((n, a), -1, np.int64),
        a=z((n, a, local_width), bool),
    )
    for i, state in enumerate(states):
        state.fill(i, buf)
    # Each dummy attention row needs at least one real key, even when it has no loss.
    for key in ("gm", "lm", "valid"):
        buf[key][live:, 0] = True
    buf["vp"][live:, :2] = True
    return {k: torch.from_numpy(v) for k, v in buf.items()}, actions, local


def panorama(model, views, loc, nav, mask):
    """Same frozen panorama operations, using the padded mask supplied by State.fill."""
    # The released forward uses max(view_lens) for its mask. That is shorter
    # than the padded tensor and would trigger a device-to-host reduction.
    emb = model.img_embeddings
    value = emb.img_layer_norm(emb.img_linear(views))
    token_type = model.embeddings.token_type_embeddings.weight[1]
    value = (
        value
        + emb.loc_layer_norm(emb.loc_linear(loc))
        + emb.nav_type_embedding(nav)
        + token_type
    )
    value = emb.layer_norm(value)
    if emb.pano_encoder is not None:
        value = emb.pano_encoder(value, src_key_padding_mask=~mask)
    return value


def gather_columns(value, ids):
    return value.gather(1, ids.unsqueeze(-1).expand(-1, -1, value.size(-1)))


class PackedBatch:
    """Only encode observations. The original Trial retains all navigation and loss logic."""

    def __init__(self, original, device, router_device):
        self.State = original.State
        self.encode = original.evaluate.encode_batch
        self.device = device
        self.router_device = router_device

    # The original rollout passes the raw photos through asgpu. Reorder
    # them on the host first so this gather produces no variable MPS graph.
    asgpu = staticmethod(torch.from_numpy)

    @torch.no_grad()
    def text_emb(self, model, tokens):
        size = bucket(max(map(len, tokens)), "text")
        ids = np.zeros((len(tokens), size), np.int64)
        mask = np.zeros_like(ids, dtype=bool)
        for i, seq in enumerate(tokens):
            ids[i, : len(seq)] = seq
            mask[i, : len(seq)] = True
        valid = torch.from_numpy(mask).to(self.device)
        return model.forward_text(torch.from_numpy(ids).to(self.device), valid), valid

    @torch.no_grad()
    def features(self, model, states, raw, ctx, mask, history, slot, t, drop):
        total, horizon, width, dim = history.shape
        live = len(states)
        # Full MPS reuses the same row count in the policy's backward graph.
        # The CPU policy can shrink the frozen encoder in pairs instead.
        n = (
            total
            if self.router_device == "mps"
            else min(total, bucket(live, "hybrid_rows"))
        )
        b, actions, local = buffers(states, n, horizon, width)
        # A permutation maps the shrinking active set back to original slots.
        # Inactive slots cannot re-enter this rollout or contribute supervision.
        order = list(slot) + [i for i in range(total) if i not in slot]
        if sorted(order) != list(range(total)) or len(slot) != live:
            raise ValueError("invalid active slots")
        rows = torch.tensor(order[:n], dtype=torch.long)
        images = gather_columns(raw, b["id"]).to(self.device)
        # Never consume RNG for added padding positions.
        images = F.dropout(images, p=drop, training=bool(drop))
        length = b["nav"].size(1)
        full = images.new_zeros((n, length, images.size(-1)))
        full[:live, : images.size(1)] = images
        x = {
            k: b[k].to(self.device)
            for k in (
                "loc",
                "nav",
                "vp",
                "step",
                "pos",
                "gm",
                "dist",
                "visited",
                "mapping",
                "loc_pos",
            )
        }
        rows_dev = rows.to(self.device)
        valid = x["vp"][:, 1:]
        pano = panorama(model, full, x["loc"], x["nav"], valid)
        mean = (pano * valid.unsqueeze(-1)).sum(1) / valid.sum(1, keepdim=True)
        # Mapping contains zeros at every unused timestep and bearing.
        history[rows_dev, t] = torch.cat(
            (mean[:, None], pano[:, : width - 1]), 1
        ).float()
        glob = x["mapping"].flatten(2) @ history[rows_dev].reshape(n, -1, dim)
        txt, tm = ctx[rows_dev], mask[rows_dev]
        g, local_codes = self.encode(
            model,
            txt,
            tm,
            glob,
            x["step"],
            x["pos"],
            x["gm"],
            x["dist"],
            x["visited"],
            F.pad(pano, (0, 0, 1, 0)),
            x["loc_pos"],
            x["vp"],
        )

        take = b["selected"]
        rel = gather_columns(b["dist"], take).gather(
            2, take[:, None, :].expand(-1, take.size(1), -1)
        )
        # Keep the exact half -> float boundary of the released observations.
        policy = self.router_device
        active_actions = b["valid"][:live, :actions]
        if policy == "cpu":
            take = take[:live, :actions]
            return dict(
                text=txt[:live].cpu().half().float(),
                tm=tm[:live].cpu(),
                g=gather_columns(g.cpu()[:live], take).half().float(),
                l=local_codes.cpu()[:live, :local].half().float(),
                gm=active_actions,
                lm=b["lm"][:live, :local],
                d=b["d"][:live, :actions],
                p=gather_columns(b["pos"][:live], take).half().float(),
                a=b["a"][:live, :actions, :local],
                dist=rel[:live, :actions, :actions].half().float(),
            )
        packed = dict(
            text=txt.half().float(),
            tm=tm,
            g=gather_columns(g, take.to(policy)).half().float(),
            l=local_codes[:, : b["lm"].size(1)].half().float(),
            gm=b["valid"].to(policy),
            lm=b["lm"].to(policy),
            d=b["d"].to(policy),
            p=gather_columns(b["pos"], take).half().float().to(policy),
            a=b["a"].to(policy),
            dist=rel.half().float().to(policy),
        )
        return dict(gm=active_actions, packed=packed)


class PackedRouter(nn.Module):
    """Crop only after copying the small action scores, keeping autograd connected."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        live, actions = x["gm"].shape
        return {"f": self.model(x["packed"])["f"].cpu()[:live, :actions]}


def prepare(trial, router_device):
    if trial.step or trial.opt.state:
        raise ValueError("set placement before restoring any training state")
    trial.batch = PackedBatch(trial.batch, trial.device, router_device)
    if router_device == "mps":
        trial.net = PackedRouter(trial.net).train()
        trial.anchor = PackedRouter(trial.anchor).eval()
    elif router_device == "cpu":
        trial.net.cpu()
        trial.anchor.cpu()
        opts = {
            k: trial.opt.defaults[k] for k in ("lr", "weight_decay", "foreach", "fused")
        }
        trial.opt = torch.optim.AdamW(trial.net.parameters(), **opts)
    else:
        raise ValueError(router_device)
