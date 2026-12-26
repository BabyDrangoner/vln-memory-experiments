"""Replay the first six native CUDA updates with selected Router axes padded.

The parent collects one immutable CPU snapshot in memory. Each fresh worker
receives identical tensors via stdin and never loads any navigation data.
Only legal-action scoring and the corresponding backward pass are timed.
"""

import argparse
import fcntl
import gc
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from unittest.mock import patch

import torch

from bench import PARENT_SHA, check, checkpoint_source, restore, revision, sha, write
from router_graph import stage


AXES = "BTAL"
LAYOUTS = ("", "TAL", "BAL", "BTL", "BTA", "BTAL")


def dims(x):
    return (*x["tm"].shape, x["gm"].size(1), x["lm"].size(1))


def pad(x, maximum, axes):
    b, t, g, local = (
        hi if a in axes else n for a, n, hi in zip(AXES, dims(x), maximum, strict=True)
    )
    sizes = dict(
        text=(b, t, 768),
        tm=(b, t),
        g=(b, g, 768),
        l=(b, local, 768),
        gm=(b, g),
        lm=(b, local),
        d=(b, g),
        p=(b, g, 7),
        a=(b, g, local),
        dist=(b, g, g),
    )
    check(sizes.keys() == x.keys(), "unknown Router fields")
    target = {k: x[k].new_empty(shape) for k, shape in sizes.items()}
    stage(target, x)
    return target


def grad(net):
    return (
        torch.nn.utils.parameters_to_vector([p.grad for p in net.parameters()])
        .detach()
        .cpu()
    )


def capture():
    from restart import Decisions
    import model

    job = restore()
    tracker = Decisions(job.memory)
    clip = torch.nn.utils.clip_grad_norm_
    batches = []

    def record(module, inputs, out):
        p = dict(
            x={k: v.detach().cpu() for k, v in inputs[0].items()},
            f=out["f"].detach().cpu(),
        )

        def upstream(d):
            p["grad"] = d.detach().cpu()

        out["f"].register_hook(upstream)
        batch["panels"].append(p)

    def before_clip(*args, **kwargs):
        batch["reference"] = grad(job.net)
        return clip(*args, **kwargs)

    with (
        job.net.register_forward_hook(record),
        patch.object(torch.nn.utils, "clip_grad_norm_", before_clip),
    ):
        for _ in range(6):
            batch = dict(
                panels=[],
                params={k: v.detach().cpu() for k, v in job.net.state_dict().items()},
            )
            metrics = job.advance()
            check(
                metrics["states"] == sum(len(p["x"]["tm"]) for p in batch["panels"]),
                "missing native states",
            )
            batch["decisions"] = tracker.take(metrics["states"])
            check(
                "reference" in batch and all("grad" in p for p in batch["panels"]),
                "missing native gradient",
            )
            batches.append(batch)

    return dict(
        batches=batches,
        model=sha(Path(model.__file__)),
        train=job.net.training,
        tf32=torch.backends.cuda.matmul.allow_tf32,
    )


def replay(snapshot, axes):
    import model

    batches = snapshot["batches"]
    check(snapshot["model"] == sha(Path(model.__file__)), "wrong Router code")
    torch.backends.cuda.matmul.allow_tf32 = snapshot["tf32"]
    net = model.Router()
    del net.g_read, net.l_read
    net.cuda().train(snapshot["train"])
    all_panels = [p for b in batches for p in b["panels"]]
    maximum = [
        max(axis) for axis in zip(*(dims(p["x"]) for p in all_panels), strict=True)
    ]
    shapes = set()
    for p in all_panels:
        x = pad(p["x"], maximum, axes)
        shapes.add(dims(x))
        p["padded"] = {k: v.cuda() for k, v in x.items()}
        g = p["grad"]
        upstream = g.new_zeros(x["gm"].shape)
        upstream[: len(g), : g.size(1)].copy_(g)
        p["upstream"] = upstream.cuda()
    rounds = []
    for _ in range(5):
        fwd = bwd = logit_error = grad_error = 0.0
        for b in batches:
            net.load_state_dict(b["params"], strict=True)
            net.zero_grad(set_to_none=True)
            ps = b["panels"]
            up = [p["upstream"] for p in ps]
            torch.cuda.synchronize()
            start = time.perf_counter()
            ys = [net(p["padded"])["f"] for p in ps]
            torch.cuda.synchronize()
            middle = time.perf_counter()
            torch.autograd.backward(ys, up)
            torch.cuda.synchronize()
            end = time.perf_counter()
            fwd += (middle - start) * 1e3
            bwd += (end - middle) * 1e3
            for y, p in zip(ys, ps, strict=True):
                mask = p["x"]["gm"]
                valid = y.detach().cpu()[: len(mask), : mask.size(1)][mask]
                err = (valid - p["f"][mask]).abs().max().item()
                check(err < 1e-4, "logit mismatch")
                logit_error = max(logit_error, err)
            target = b["reference"]
            err = float((grad(net) - target).norm() / target.norm())
            check(err < 1e-4, "gradient mismatch")
            grad_error = max(grad_error, err)
        rounds.append(
            dict(
                forward_ms=fwd,
                backward_ms=bwd,
                max_logit_abs=logit_error,
                max_grad_relative=grad_error,
            )
        )
    return dict(padded=axes, maximum=maximum, unique=len(shapes), rounds=rounds)


def experiment(out):
    check(not out.exists(), "new result required")
    checkpoint_source()
    sample = capture()
    gc.collect()
    torch.cuda.empty_cache()
    buf = io.BytesIO()
    torch.save(sample, buf)
    payload = buf.getvalue()
    digest = hashlib.sha256(payload).hexdigest()
    runs = []
    for layout in (*LAYOUTS, *reversed(LAYOUTS)):
        process = subprocess.run(
            [sys.executable, "-B", __file__, "--worker", layout, "--digest", digest],
            input=payload,
            stdout=subprocess.PIPE,
            check=True,
        )
        result = json.loads(process.stdout)
        runs.append(result)
        print(
            "padded",
            layout or "none",
            "shapes",
            result["unique"],
            "first ms",
            round(
                sum(result["rounds"][0][k] for k in ("forward_ms", "backward_ms")), 1
            ),
            flush=True,
        )
    panels = [p for b in sample["batches"] for p in b["panels"]]
    write(
        out,
        dict(
            **revision(),
            torch=str(torch.__version__),
            threads=torch.get_num_threads(),
            model=sample["model"],
            tf32=sample["tf32"],
            device=torch.cuda.get_device_name(),
            parent=PARENT_SHA,
            sha256=digest,
            decisions=[b["decisions"] for b in sample["batches"]],
            panels=len(panels),
            states=sum(len(p["f"]) for p in panels),
            runs=runs,
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path, nargs="?")
    p.add_argument("--worker", choices=LAYOUTS)
    p.add_argument("--digest")
    a = p.parse_args()
    check(__debug__, "keep assertions enabled")
    if a.worker is None:
        check(a.output is not None, "output required")
        with (Path("/dev/shm") / f"farstop-cuda-{os.getuid()}.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            experiment(a.output)
    else:
        data = sys.stdin.buffer.read()
        check(hashlib.sha256(data).hexdigest() == a.digest, "incorrect worker input")
        sample = torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
        print(json.dumps(replay(sample, a.worker), allow_nan=False))
