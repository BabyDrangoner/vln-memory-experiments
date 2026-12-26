"""Separate synchronized phase timings from normal training and CUDA activity traces."""

from collections import Counter
from contextlib import ExitStack, contextmanager
from functools import wraps
from time import perf_counter
from unittest.mock import patch

import torch


class Phases:
    def __init__(self):
        self.times = Counter()
        self.calls = Counter()
        self.shapes = []
        self.stack = []

    def wrap(self, fn, key):
        @wraps(fn)
        def call(*a, **kw):
            if torch.cuda.is_current_stream_capturing():
                return fn(*a, **kw)
            if key == "router":
                x = a[0]
                self.shapes.append([*x["tm"].shape, x["gm"].size(1), x["lm"].size(1)])
            torch.cuda.synchronize()
            start = perf_counter()
            self.stack.append(0.0)
            out = fn(*a, **kw)
            torch.cuda.synchronize()
            dt = (perf_counter() - start) * 1000
            self.times[key] += dt - self.stack.pop()
            self.calls[key] += 1
            if self.stack:
                self.stack[-1] += dt
            return out

        return call

    @contextmanager
    def install(self, j, impl):
        import batch

        with ExitStack() as stack:

            def add(obj, name, key):
                stack.enter_context(
                    patch.object(obj, name, self.wrap(getattr(obj, name), key))
                )

            add(batch.text_emb, "__wrapped__", "text")
            add(batch.features, "__wrapped__", "features")
            add(j.model, "forward_panorama_per_step", "panorama")
            add(batch.evaluate, "encode_batch", "graph")
            add(j.net, "forward", "router")
            add(j.anchor, "forward", "anchor")
            add(torch.Tensor, "backward", "backward")
            add(torch.nn.utils, "clip_grad_norm_", "clip")
            add(j.opt, "step", "adamw")
            for f in ("ranking", "near_ce", "masked_anchor", "region_stats"):
                if hasattr(impl, f):
                    add(impl, f, "objectives")
            if hasattr(impl, "FarStop"):
                for f in ("add", "finish"):
                    add(impl.FarStop, f, "objectives")
            if hasattr(impl, "Rollout"):
                for f, k in (("online", "online"), ("finish", "batch_loss")):
                    add(impl.Rollout, f, k)
            yield

    def report(self, wall):
        return dict(
            phases_ms={**self.times, "other": wall - sum(self.times.values())},
            calls=dict(self.calls),
            shapes=self.shapes,
        )
