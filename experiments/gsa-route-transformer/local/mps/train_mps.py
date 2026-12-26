"""Opt-in packed training for MPS. The original local trainer and its checkpoints stay independent."""

import argparse
import random
import re
import subprocess
import sys
import time
from contextlib import closing
from pathlib import Path

import numpy as np
import torch

from packing import UNITS, prepare

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import train as base  # noqa: E402
import mac_checkpoint as checkpoint  # noqa: E402


def identity(args, data, assets, sources):
    cfg = base.identity(args, data, assets, sources)
    files = [HERE / "train_mps.py", HERE / "packing.py", HERE / "requirements.txt"]
    revision = subprocess.check_output(
        ["git", "log", "-1", "--format=%H", "--", *[f.name for f in files]],
        cwd=HERE,
        text=True,
    ).strip()
    cfg.update(
        version=2,
        experiment="local-farstop-packed",
        packing=dict(
            revision=revision,
            source={p.name: checkpoint.sha(p) for p in files},
            units=UNITS,
            router_device=args.router_device,
        ),
    )
    return cfg


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("runtime", "data", "weights", "features", "candidates", "output"):
        p.add_argument("--" + name, required=True, type=Path)
    p.add_argument(
        "--router-device",
        choices=("mps", "cpu"),
        default="mps",
        help="Keep the GR-DUET encoders on MPS in either mode",
    )
    p.add_argument("--steps", type=int, default=2, help="absolute target update count")
    p.add_argument("--seed", type=int, default=627)
    p.add_argument(
        "--limit",
        type=int,
        default=128,
        help="instructions per train_fit stream, 0 uses the full streams",
    )
    p.add_argument("--save-every", type=int, default=320)
    p.add_argument("--resume", metavar="SHA256")
    p.set_defaults(device="mps")
    args = p.parse_args()
    if (
        min(args.steps, args.save_every) < 1
        or args.limit < 0
        or not 0 <= args.seed < 2**32
    ):
        p.error("invalid steps, save interval, limit or seed")
    if args.resume is not None and not re.fullmatch("[0-9a-f]{64}", args.resume):
        p.error("provide the full lowercase SHA-256 of the latest saved checkpoint")
    if not torch.backends.mps.is_available():
        p.error("MPS is required for the encoders")
    return args


def main():
    args = parse_args()
    sources = base.runtime(args.runtime)
    from mac_trial import Trial

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    assets = base.verify(args.data, args.weights, args.features)
    with closing(
        base.TrainingData(args.data, args.features, args.limit, args.seed)
    ) as data:
        cfg = identity(args, data, assets, sources)
        with checkpoint.run_directory(args.output, cfg, args.resume):
            trial = Trial(args, data)
            prepare(trial, args.router_device)
            if args.resume:
                checkpoint.restore(args.output, trial, cfg, args.resume)
            if trial.step >= args.steps:
                raise ValueError("target must exceed the restored step")
            base.log(
                encoder="mps",
                router=args.router_device,
                units=UNITS,
                frozen=trial.frozen,
                trainable=trial.trainable,
                resumed=trial.step,
                sampler=data.identity,
            )
            torch.mps.synchronize()
            with (args.output / f"metrics-{time.time_ns()}.jsonl").open(
                "x", buffering=1
            ) as out:
                while trial.step < args.steps:
                    start = time.perf_counter()
                    stats = trial.advance()
                    torch.mps.synchronize()
                    out.write(
                        base.log(**stats, seconds=round(time.perf_counter() - start, 6))
                        + "\n"
                    )
                    if trial.step % args.save_every == 0 or trial.step == args.steps:
                        base.log(checkpoint=checkpoint.save(args.output, trial, cfg))


if __name__ == "__main__":
    main()
