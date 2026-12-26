"""Time unchanged local FarStop rollouts and repeat identical shapes in-process."""

import argparse
import hashlib
import json
import os
import random
import sys
import time
from collections import Counter
from contextlib import ExitStack, closing
from functools import wraps
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[1]))
import train  # noqa: E402
from mac_data import TrainingData, verify  # noqa: E402
from layouts import bucket_graph, configure  # noqa: E402


def sync(device):
    if device == "mps":
        torch.mps.synchronize()


class Phases:
    """Exclusive wall time. Drain pending GPU work at major boundaries only."""

    def __init__(self, device):
        self.device = device
        self.wall = Counter()
        self.calls = Counter()
        self.stack = []
        self.shapes = []

    def watch(self, context, owner, attr, tag, drain=False):
        method = getattr(owner, attr)

        @wraps(method)
        def measured(*args, **kwargs):
            if drain:
                sync(self.device)
            start = time.perf_counter_ns()
            self.stack.append(0)
            result = method(*args, **kwargs)
            if drain:
                sync(self.device)
            dt = time.perf_counter_ns() - start
            self.wall[tag] += dt - self.stack.pop()
            self.calls[tag] += 1
            if self.stack:
                self.stack[-1] += dt
            if tag == "feature_pack":
                # B, language, candidate actions, local actions, graph nodes, panorama.
                live = args[1]
                self.shapes.append(
                    [
                        len(live),
                        result["tm"].size(1),
                        result["gm"].size(1),
                        result["lm"].size(1),
                        max(len(s.all) for s in live),
                        max(len(s.ids) for s in live),
                    ]
                )
            return result

        context.enter_context(patch.object(owner, attr, measured))

    def instrument(self, c, t):
        import mac_trial as impl

        for owner, attr, tag in (
            (t.batch, "text_emb", "text"),
            (t.batch, "features", "feature_pack"),
            (t.encoder, "forward_panorama_per_step", "panorama"),
            (t.batch.evaluate, "encode_batch", "graph"),
            (t.net, "forward", "router"),
            (t.anchor, "forward", "anchor"),
            (torch.autograd, "backward", "backward"),
            (torch.nn.utils, "clip_grad_norm_", "clip"),
            (t.opt, "step", "adamw"),
        ):
            self.watch(c, owner, attr, tag, True)
        for owner, attr, tag in (
            (t.batch, "asgpu", "input_copy"),
            (t.data, "photos", "hdf5"),
            (torch.Tensor, "cpu", "output_copy"),
            (t.memory, "enter", "navigation"),
            (t.memory, "correct", "navigation"),
            (t.batch.State, "target", "navigation"),
            (t.batch.State, "move", "navigation"),
            (t.batch.State, "fill", "navigation"),
            (impl, "ranking", "objectives"),
            (impl, "near_ce", "objectives"),
            (impl, "masked_anchor", "objectives"),
            (impl.FarStop, "add", "objectives"),
            (impl.FarStop, "finish", "objectives"),
        ):
            self.watch(c, owner, attr, tag)

    def measure(self, trial, mode):
        with ExitStack() as c:
            if mode == "trace":
                self.instrument(c, trial)
            sync(self.device)
            start = time.perf_counter_ns()
            stats = trial.advance()
            sync(self.device)
            duration = time.perf_counter_ns() - start
        row = dict(mode=mode, step=trial.step, ms=duration / 1e6, stats=stats)
        if mode == "trace":
            self.wall["other"] = duration - sum(self.wall.values())
            if (
                self.wall["other"] < 0
                or sum(x[0] for x in self.shapes) != stats["states"]
            ):
                raise ValueError("invalid phase accounting")
            row.update(
                ms_by_phase={k: v / 1e6 for k, v in self.wall.items()},
                calls=dict(self.calls),
                shapes=self.shapes,
            )
        if self.device == "mps":
            row.update(
                mps_alloc=torch.mps.current_allocated_memory(),
                mps_driver=torch.mps.driver_allocated_memory(),
            )
        return row


def digest(net):
    h = hashlib.sha256()
    for tensor in net.state_dict().values():
        h.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def run(args):
    from mac_trial import Trial

    sources = train.checkpoint.sha(train.GSA / "sources.json")
    assets = verify(args.data, args.weights, args.features)
    with closing(TrainingData(args.data, args.features, args.limit, args.seed)) as data:
        config = train.identity(args, data, assets, sources)
        initial = data.state_dict()
        expected = None
        with args.output.open("x", buffering=1) as f:

            def emit(**kwargs):
                f.write(json.dumps(kwargs, sort_keys=True, allow_nan=False) + "\n")

            emit(
                config=config,
                profiler=train.checkpoint.sha(HERE),
                modes=args.modes,
                layout=args.layout,
                fixed_graph=args.fixed_graph,
                layouts=train.checkpoint.sha(HERE.with_name("layouts.py")),
                steps=args.steps,
            )
            for number, mode in enumerate(args.modes.split(","), 1):
                random.seed(args.seed)
                np.random.seed(args.seed)
                torch.manual_seed(args.seed)
                data.load_state_dict(initial)
                trial = Trial(args, data)
                configure(trial, args.layout)
                if args.fixed_graph:
                    bucket_graph(trial)
                print(f"Round {number} {mode}, pid={os.getpid()}", flush=True)
                stats = []
                for _ in range(args.steps):
                    row = Phases(args.device).measure(trial, mode)
                    emit(round=number, **row)
                    stats.append(row["stats"])
                    print(f"  step {trial.step} {row['ms']:.1f} ms", flush=True)
                state = (stats, digest(trial.net), trial.memory.state_dict()["sha256"])
                emit(
                    round=number,
                    router=state[1],
                    memory=state[2],
                    exact_replay=(expected is None or state == expected),
                )
                if expected is None:
                    expected = state
                elif state != expected:
                    raise ValueError("different rollout or parameter update on replay")
                del trial


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("runtime", "data", "features", "weights", "candidates", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "mps"), required=True)
    parser.add_argument("--seed", type=int, default=627)
    parser.add_argument("--steps", type=int, default=6)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--modes", default="trace,trace,plain")
    parser.add_argument(
        "--layout", choices=("native", "fixed", "cpu-router"), default="native"
    )
    parser.add_argument("--fixed-graph", action="store_true")
    args = parser.parse_args()
    if args.steps < 1 or set(args.modes.split(",")) - {"plain", "trace"}:
        parser.error("invalid steps or modes")
    train.runtime(args.runtime)
    run(args)


if __name__ == "__main__":
    main()
