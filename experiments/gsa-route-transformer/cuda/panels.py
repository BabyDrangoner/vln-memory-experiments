"""Reusable CUDA navigation panel. Random draws always use unpadded dimensions."""

import numpy as np
import torch
from torch.nn import functional as F

import batch
from fork_plan import RECIPE


def layout(rows, nodes=40, actions=32, local=16, views=40):
    """One contiguous transfer for all the small NumPy inputs."""
    n = rows
    return dict(
        id=("i8", (n, views)),
        nav=("i8", (n, views)),
        loc=("f4", (n, views, 7)),
        step=("i8", (n, nodes)),
        pos=("f4", (n, nodes, 7)),
        gm=("?", (n, nodes)),
        visited=("?", (n, nodes)),
        lm=("?", (n, local)),
        vp=("?", (n, views + 1)),
        loc_pos=("f4", (n, views + 1, 14)),
        dist=("f4", (n, nodes, nodes)),
        mapping=("f4", (n, nodes, 15, 16)),
        selected=("i8", (n, actions)),
        valid=("?", (n, actions)),
        d=("i8", (n, actions)),
        a=("?", (n, actions, local)),
        photos=("i8", (n,)),
        rows=("i8", (n,)),
        where=("i8", (n,)),
    )


def storage(shapes, device):
    offset = 0
    regions = {}
    for name, (dtype, size) in shapes.items():
        nb = int(np.prod(size)) * np.dtype(dtype).itemsize
        regions[name] = (offset, nb, torch.from_numpy(np.zeros(1, dtype)).dtype, size)
        offset += (nb + 15) // 16 * 16
    raw = torch.empty(
        offset, dtype=torch.uint8, device=device, pin_memory=device == "cpu"
    )
    buf = {
        k: raw[i : i + b].view(dt).view(size) for k, (i, b, dt, size) in regions.items()
    }
    if device == "cpu":
        buf = {k: v.numpy() for k, v in buf.items()}
    return raw, buf


def fill(buf, states, photos, slots, t):
    n = len(slots)
    size = buf["rows"].size
    if len(states) != n or len(set(slots)) != n or not set(slots) <= set(range(8)):
        raise ValueError("invalid rollout rows")
    buf["d"].fill(-1)
    for i, s in enumerate(states):
        s.fill(i, buf)
    buf["gm"][n:, 0] = True
    buf["vp"][n:, :2] = True
    buf["valid"][n:, 0] = True
    buf["lm"][n:, 0] = True
    buf["photos"][:n] = photos
    buf["rows"][:] = slots + [i for i in range(8) if i not in slots][: size - n]
    buf["where"][:] = buf["rows"] * 15 + t


def panorama(model, images, b):
    # Same projection, position/type embeddings and mask as the released
    # panorama forward. No CPU-created token or device reduction for lengths.
    emb = model.img_embeddings
    x = emb.img_layer_norm(emb.img_linear(images))
    x = (
        x
        + emb.loc_layer_norm(emb.loc_linear(b["loc"]))
        + emb.nav_type_embedding(b["nav"])
        + model.embeddings.token_type_embeddings.weight[1]
    )
    x = emb.layer_norm(x)
    m = b["vp"][:, 1:]
    if emb.pano_encoder is not None:
        x = emb.pano_encoder(x, src_key_padding_mask=~m)
    return x, m


def gather(x, idx):
    return x.gather(1, idx[:, :, None].expand(-1, -1, x.size(2)))


class Panel:
    def __init__(self, encoder, rows):
        self.owner = encoder
        self.rows = rows
        size = layout(rows)
        self.host, self.b = storage(size, "cpu")
        self.device, self.x = storage(size, "cuda")
        self.images = torch.zeros((rows, 40, 512), device="cuda")
        self.graph = None
        self.outputs = None

    def compute(self):
        enc = self.owner
        model = enc.job.model
        b = self.x
        with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            pano, pm = panorama(model, self.images, b)
            mean = (pano * pm[:, :, None]).sum(1) / pm.sum(1)[:, None]
            block = torch.cat((mean[:, None], pano[:, :15]), dim=1)
            enc.history.view(-1, 16, 768).index_copy_(0, b["where"], block.float())
            history = enc.history.index_select(0, b["rows"])
            glob = b["mapping"].flatten(2) @ history.flatten(1, 2)
            text = enc.ctx.index_select(0, b["rows"])
            mask = enc.tm.index_select(0, b["rows"])
            g, local_codes = batch.evaluate.encode_batch(
                model,
                text,
                mask,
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
        dist = gather(b["dist"], take).gather(
            2, take[:, None, :].expand(-1, take.size(1), -1)
        )
        x = dict(
            text=text.half().float(),
            tm=mask,
            g=gather(g, take).half().float(),
            l=local_codes[:, :16].half().float(),
            gm=b["valid"],
            lm=b["lm"],
            d=b["d"],
            p=gather(b["pos"], take).half().float(),
            a=b["a"],
            dist=dist.half().float(),
        )
        return x, enc.job.net(x)["f"].masked_fill(~x["gm"], -torch.inf)

    def replay(self):
        if self.graph is None:
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3):
                    self.compute()
            torch.cuda.current_stream().wait_stream(stream)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=stream):
                self.outputs = self.compute()
        self.graph.replay()
        return self.outputs

    def forward(self, states, photos, slots, t, v, a, local_width, txt):
        # The previous action has already reached the host at this point.
        # No pending transfer can still be reading this pinned buffer.
        self.host.zero_()
        fill(self.b, states, photos, slots, t)
        self.device.copy_(self.host, non_blocking=True)
        n = len(slots)
        raw = self.owner.job.learner.images.index_select(0, self.x["photos"][:n])
        ordered = gather(raw, self.x["id"][:n, :v])
        self.images.zero_()
        self.images[:n, :v].copy_(
            F.dropout(ordered, p=RECIPE["dropout"], training=True)
        )
        panel, logits = self.replay() if self.owner.graphed else self.compute()
        # Graph outputs and input masks share static addresses. Snapshot
        # only real rows before reusing those buffers on the next decision.
        cuts = {"text": txt, "tm": txt, "l": local_width, "lm": local_width}
        x = {}
        for key, buf in panel.items():
            part = buf[:n, : cuts.get(key, a)]
            if key == "a":
                part = part[:, :, :local_width]
            if key == "dist":
                part = part[:, :, :a]
            x[key] = part.clone(memory_format=torch.contiguous_format)
        return x, logits[:n, :a].contiguous()


class Encoder:
    def __init__(self, job, mode):
        if mode not in ("packed", "graph", "split"):
            raise ValueError(mode)
        self.job = job
        self.mode = mode
        self.graphed = mode != "packed"
        self.panels = {}
        self.calls = 0
        self.fallback = 0
        self.history = torch.zeros((8, 15, 16, 768), device="cuda")
        self.ctx = None
        self.tm = None

    def __call__(self, live, photos, text, mask, history, slots, t):
        if t == 0:
            self.history.zero_()
            if self.ctx is None:
                self.ctx = text.new_zeros((8, 80, 768))
                self.tm = mask.new_zeros((8, 80))
            if text.size(1) <= 80:
                self.ctx.zero_()
                self.tm.zero_()
                self.ctx[:, : text.size(1)].copy_(text)
                self.tm[:, : text.size(1)].copy_(mask)
        v = max(len(s.ids) for s in live)
        a = max(len(s.acts) for s in live)
        local_width = max(len(s.local) for s in live)
        nodes = max(len(s.all) for s in live)
        self.calls += 1
        if v > 40 or a > 32 or local_width > 16 or nodes > 40 or text.size(1) > 80:
            self.fallback += 1
            with torch.autocast("cuda", dtype=torch.bfloat16):
                x = batch.features.__wrapped__(
                    self.job.model,
                    live,
                    self.job.learner.images[photos],
                    text,
                    mask,
                    self.history,
                    slots,
                    t,
                    RECIPE["dropout"],
                )
            return x, self.job.net(x)["f"].masked_fill(~x["gm"], -torch.inf)
        n = 8 if self.mode != "split" or len(slots) > 4 else 4
        if n not in self.panels:
            self.panels[n] = Panel(self, n)
        return self.panels[n].forward(
            live, photos, slots, t, v, a, local_width, text.size(1)
        )
