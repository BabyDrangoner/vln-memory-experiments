"""Separate synchronized phase timings from normal training and CUDA activity traces."""

from collections import Counter
from contextlib import ExitStack, contextmanager
from functools import wraps
import json
from pathlib import Path
from tempfile import TemporaryDirectory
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


def activities(step):
    """One instrumented update. Summarize CUDA activity without retaining large traces."""
    with torch.profiler.profile(
        activities=[
            torch.profiler.ProfilerActivity.CPU,
            torch.profiler.ProfilerActivity.CUDA,
        ]
    ) as prof:
        metrics = step()
        torch.cuda.synchronize()
    with TemporaryDirectory(dir="/dev/shm") as tmp:
        f = Path(tmp) / "trace.json"
        prof.export_chrome_trace(str(f))
        events = json.loads(f.read_bytes())["traceEvents"]
    counts = Counter()
    runtime = Counter()
    work = Counter()
    busy = []
    kernels = Counter()
    for e in events:
        cat = e.get("cat")
        if e.get("ph") != "X":
            continue
        name = e["name"]
        if cat in ("cuda_runtime", "cuda_driver"):
            counts[name] += 1
            runtime[name] += e["dur"]
        elif cat in ("kernel", "gpu_memcpy", "gpu_memset"):
            work[cat] += e["dur"]
            busy.append((e["ts"], e["ts"] + e["dur"]))
            if cat == "kernel":
                kernels[name] += 1
    if not kernels:
        raise RuntimeError("no CUDA kernel events captured")
    total = end = 0
    for start, stop in sorted(busy):
        total += max(0, stop - max(start, end))
        end = max(end, stop)
    return metrics, dict(
        kernel_count=kernels.total(),
        gpu_busy_us=round(total, 2),
        gpu_span_us=round(end - min(busy)[0], 2),
        work_us=work,
        runtime_calls=counts,
        runtime_us=runtime,
    )
