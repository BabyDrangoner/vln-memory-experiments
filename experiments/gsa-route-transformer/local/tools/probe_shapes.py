"""Replay exactly the same Router inputs, weights and upstream gradients in two layouts.

Use separate processes per layout. No GR-DUET, data loading, padding, transfers or
optimizer work is timed. The frozen encoder still runs to generate real CPU panels.
"""

import argparse
import hashlib
import json
import random
import time
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from profile_train import TrainingData, sync, train, verify
from mac_device import router
from layouts import padded


def capture(args, trial):
    batches = []
    hasher = hashlib.sha256()

    def record(net, inputs, output):
        panel = dict(x=inputs[0], logits=output["f"].detach())

        def store(grad):
            panel["grad"] = grad.detach()

        output["f"].register_hook(store)
        panels.append(panel)

    def save_grads(params, *a, **kw):
        params = list(params)
        batch["reference"] = torch.nn.utils.parameters_to_vector(
            [p.grad for p in params]
        ).detach()
        return original(params, *a, **kw)

    original = torch.nn.utils.clip_grad_norm_
    with (
        trial.net.register_forward_hook(record),
        patch.object(torch.nn.utils, "clip_grad_norm_", save_grads),
    ):
        for _ in range(args.steps):
            panels = []
            batch = dict(
                panels=panels,
                params={k: v.clone() for k, v in trial.net.state_dict().items()},
            )
            trial.advance()
            batches.append(batch)
            for x in batch["params"].values():
                hasher.update(x.numpy().tobytes())
            for p in panels:
                for x in [*p["x"].values(), p["grad"]]:
                    hasher.update(x.numpy().tobytes())
    return batches, hasher.hexdigest()


def replay(batches, device, axes):
    target = [
        max(p["x"][key].shape[i] for b in batches for p in b["panels"])
        for key, i in (("tm", 0), ("tm", 1), ("gm", 1), ("lm", 1))
    ]
    shapes = set()
    net = router(device)
    for b in batches:
        for p in b["panels"]:
            x = padded(p["x"], target, axes)
            grad = torch.zeros_like(x["gm"], dtype=p["grad"].dtype)
            grad[: p["grad"].size(0), : p["grad"].size(1)] = p["grad"]
            shapes.add((*x["tm"].shape, x["gm"].size(1), x["lm"].size(1)))
            p["inputs"] = {k: v.to(device) for k, v in x.items()}
            p["upstream"] = grad.to(device)
    rounds = []
    for _ in range(3):
        forward = backward = 0.0
        logit_error = grad_error = 0.0
        for b in batches:
            net.load_state_dict(b["params"])
            net.zero_grad(set_to_none=True)
            panels = b["panels"]
            upstream = [p["upstream"] for p in panels]
            sync(device)
            start = time.perf_counter_ns()
            outputs = [net(p["inputs"])["f"] for p in panels]
            sync(device)
            middle = time.perf_counter_ns()
            torch.autograd.backward(outputs, upstream)
            sync(device)
            end = time.perf_counter_ns()
            forward += (middle - start) / 1e6
            backward += (end - middle) / 1e6
            for p, y in zip(panels, outputs, strict=True):
                keep = p["x"]["gm"]
                value = y.detach().cpu()[: keep.size(0), : keep.size(1)]
                diff = (value[keep] - p["logits"][keep]).abs().max().item()
                if not diff < 1e-4:
                    raise ValueError(f"logit mismatch {diff}")
                logit_error = max(logit_error, diff)
            actual = (
                torch.nn.utils.parameters_to_vector([p.grad for p in net.parameters()])
                .detach()
                .cpu()
            )
            ref = b["reference"]
            diff = ((actual - ref).norm() / ref.norm()).item()
            if not diff < 1e-4:
                raise ValueError(f"gradient mismatch {diff}")
            grad_error = max(grad_error, diff)
        row = dict(
            forward_ms=forward,
            backward_ms=backward,
            max_abs_logit_error=logit_error,
            max_relative_grad_l2_error=grad_error,
        )
        print(row, flush=True)
        rounds.append(row)
    return dict(
        max_shape=target,
        panels=sum(len(b["panels"]) for b in batches),
        unique_shapes=len(shapes),
        rounds=rounds,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("runtime", "data", "weights", "features", "candidates", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "mps"], required=True)
    parser.add_argument(
        "--axes",
        default="",
        help="pad selected axes: B active batch, T text, A global actions, L local actions",
    )
    parser.add_argument("--steps", type=int, default=6)
    args = parser.parse_args()
    if args.steps < 1 or set(args.axes) - set("BTAL"):
        parser.error("invalid steps or axes")
    src = train.runtime(args.runtime)
    from mac_trial import Trial

    host = SimpleNamespace(**(vars(args) | dict(seed=627, device="cpu", limit=0)))
    random.seed(host.seed)
    np.random.seed(host.seed)
    torch.manual_seed(host.seed)
    assets = verify(args.data, args.weights, args.features)
    with closing(TrainingData(args.data, args.features, 0, host.seed)) as data:
        cfg = train.identity(host, data, assets, src)
        batches, sha = capture(args, Trial(host, data))
    print("Captured", sha, flush=True)
    report = replay(batches, args.device, args.axes)
    with args.output.open("x") as f:
        json.dump(
            dict(
                device=args.device,
                axes=args.axes,
                capture=sha,
                config=cfg,
                probe=train.checkpoint.sha(Path(__file__)),
                layouts=train.checkpoint.sha(Path(__file__).with_name("layouts.py")),
                **report,
            ),
            f,
            indent=2,
            allow_nan=False,
        )


if __name__ == "__main__":
    main()
