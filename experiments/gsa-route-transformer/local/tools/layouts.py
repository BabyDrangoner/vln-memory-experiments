"""Diagnostic-only Router layouts. The normal training entry never imports this module."""

import torch


def padded(x, target, axes):
    n, t = x["tm"].shape
    a, local = x["a"].shape[1:]
    b, t, a, local = (
        hi if dim in axes else v for v, hi, dim in zip((n, t, a, local), target, "BTAL")
    )

    def pad(value, shape, fill=0):
        out = value.new_full(shape, fill)
        out[tuple(slice(s) for s in value.shape)] = value
        return out

    shapes = dict(
        text=(b, t, 768),
        tm=(b, t),
        g=(b, a, 768),
        l=(b, local, 768),
        gm=(b, a),
        lm=(b, local),
        d=(b, a),
        p=(b, a, 7),
        a=(b, a, local),
        dist=(b, a, a),
    )
    fixed = {k: pad(v, shapes[k], -1 if k == "d" else 0) for k, v in x.items()}
    # Dummy rows have valid attention keys, but contribute no loss gradient.
    for mask in ("tm", "gm", "lm"):
        fixed[mask][n:, 0] = True
    return fixed


class FixedRouter(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        n, actions = x["gm"].shape
        return {"f": self.model(x["packed"])["f"][:n, :actions]}


def configure(trial, layout):
    """In-memory controls only. Account for per-turn packing and copies in trial.advance()."""
    if layout == "native":
        return
    features = trial.batch.features
    if layout == "fixed":

        def pack(*args, **kwargs):
            x = features(*args, **kwargs)
            # Keep a single bucket on the six-step panel, grow safely on overflow.
            dims = (*x["tm"].shape, x["gm"].size(1), x["lm"].size(1))
            caps = [
                ((n + k - 1) // k) * k
                for n, k in zip(dims, (8, 80, 24, 16), strict=True)
            ]
            x["packed"] = padded(x, caps, "BTAL")
            return x

        trial.net = FixedRouter(trial.net).train()
        trial.anchor = FixedRouter(trial.anchor).eval()
        trial.batch.features = pack
    elif layout == "cpu-router":
        # Keep the very same explicit LayerNorm and initial weights. Construct a
        # new, empty optimizer before any update to bind the CPU parameters.
        if trial.step or trial.opt.state:
            raise ValueError("requires a fresh trial")
        trial.net.cpu()
        trial.anchor.cpu()
        # Replay exactly the four options set by Trial. Newer PyTorch also
        # stores private Adam defaults that AdamW does not accept as kwargs.
        settings = {
            k: trial.opt.defaults[k] for k in ("lr", "weight_decay", "foreach", "fused")
        }
        trial.opt = torch.optim.AdamW(trial.net.parameters(), **settings)

        def transfer(*args, **kwargs):
            return {k: v.cpu() for k, v in features(*args, **kwargs).items()}

        trial.batch.features = transfer
    else:
        raise ValueError(layout)


def bucket_graph(trial):
    """Stabilize the frozen graph encoder only. Keep the rollout buffers unpadded."""
    from types import SimpleNamespace

    encode = trial.batch.evaluate.encode_batch

    def wrapped(model, text, tm, img, step, pos, gm, dist, visited, local, loc_pos, lm):
        n, global_count = gm.shape
        local_count = lm.size(1)
        dims = (n, tm.size(1), global_count, local_count)
        b, t, g, v = [
            ((s + k - 1) // k) * k for s, k in zip(dims, (8, 80, 32, 40), strict=True)
        ]

        def extend(value, length, *, mask=False, pair=False):
            tail = (length,) if pair else value.shape[2:]
            out = value.new_zeros((b, length, *tail))
            out[tuple(slice(s) for s in value.shape)] = value
            if mask:
                out[n:, 0] = True
            return out

        encoded, views = encode(
            model,
            extend(text, t),
            extend(tm, t, mask=True),
            extend(img, g),
            extend(step, g),
            extend(pos, g),
            extend(gm, g, mask=True),
            extend(dist, g, pair=True),
            extend(visited, g),
            extend(local, v),
            extend(loc_pos, v),
            extend(lm, v, mask=True),
        )
        return encoded[:n, :global_count], views[:n, :local_count]

    trial.batch.evaluate = SimpleNamespace(encode_batch=wrapped)
