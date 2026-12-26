"""Fresh GSA-R2R FarStop training on Apple Silicon or CPU, train_fit only."""

import argparse
import json
import platform
import random
import subprocess
import sys
import time
from contextlib import closing
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch

import mac_checkpoint as checkpoint
from mac_data import TrainingData, verify
from mac_geometry import CANDIDATES_SHA256, FIT_SHA256

HERE = Path(__file__).resolve().parent
GSA = HERE.parent
TRAINING = GSA / "training"
MODULES = ("ablation", "forks", "arrival", "anchor", "halfstop", "farstop")


def runtime(root):
    sys.path.insert(0, str(GSA))
    import release

    files, cfg = release.sources()
    for dst, entry in files.items():
        release.verify(root / dst, entry["sha256"])
    release.verify(root / release.GRAPH, cfg["pretrained"]["sources"][release.GRAPH])
    release.verify(root / "gsa-data.json", cfg["data_manifest"])
    paths = (
        [root / x for x in ("src", "scale", "Memoir")]
        + [TRAINING]
        + [TRAINING / x for x in MODULES]
    )
    sys.path[:0] = list(map(str, paths))
    return checkpoint.sha(GSA / "sources.json")


def identity(args, data, assets, sources):
    from mac_trial import LR, FAR_WEIGHT, RECIPE, WEIGHT

    paths = [GSA / "release.py", HERE / "requirements.txt"]
    for folder in (HERE, TRAINING, *(TRAINING / x for x in MODULES)):
        paths.extend(p for p in folder.glob("*.py") if not p.name.startswith("test_"))
    # Documentation-only changes do not invalidate a local training checkpoint.
    revision = subprocess.check_output(
        [
            "git",
            "log",
            "-1",
            "--format=%H",
            "--",
            *sorted(str(p.relative_to(GSA)) for p in paths),
        ],
        cwd=GSA,
        text=True,
    ).strip()
    return dict(
        version=1,
        revision=revision,
        sources=sources,
        code={str(p.relative_to(GSA)): checkpoint.sha(p) for p in paths},
        assets=assets,
        candidates=CANDIDATES_SHA256,
        geometry=FIT_SHA256,
        device=args.device,
        threads=torch.get_num_threads(),
        python=platform.python_version(),
        system=platform.platform(),
        packages={
            k: version(k)
            for k in ("torch", "transformers", "numpy", "networkx", "h5py", "ijson")
        },
        experiment="local-farstop-fresh",
        sampler=data.identity,
        encoder="released GR-DUET frozen",
        router="seeded fresh",
        anchor="frozen initial router",
        recipe=dict(
            batch=4,
            sampled=4,
            horizon=RECIPE["horizon"],
            weight_decay=0.01,
            lr=LR,
            teacher=RECIPE["teacher_weight"],
            rank=RECIPE["rank_weight"],
            anchor=WEIGHT,
            far=FAR_WEIGHT,
            dropout=RECIPE["dropout"],
            clip=RECIPE["gradient_clip"],
        ),
    )


def log(**values):
    line = json.dumps(values, sort_keys=True, allow_nan=False)
    print(line, flush=True)
    return line


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("runtime", "data", "weights", "features", "candidates", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "mps"), default="mps")
    parser.add_argument(
        "--steps", type=int, default=2, help="absolute target update count"
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=128,
        help="instructions per train_fit source, 0 for full streams",
    )
    parser.add_argument("--seed", type=int, default=627)
    parser.add_argument("--save-every", type=int, default=320)
    parser.add_argument(
        "--resume",
        metavar="SHA256",
        help="SHA of latest complete checkpoint in the same output",
    )
    args = parser.parse_args()
    if (
        args.steps < 1
        or args.save_every < 1
        or args.limit < 0
        or not 0 <= args.seed < 2**32
    ):
        parser.error("invalid steps, save interval, limit or seed")
    if args.resume is not None and (
        len(args.resume) != 64 or set(args.resume) - set("0123456789abcdef")
    ):
        parser.error("provide the full lowercase checkpoint digest")
    if args.device == "mps" and not torch.backends.mps.is_available():
        parser.error(
            "MPS unavailable, explicitly select --device cpu in a fresh output"
        )
    sources = runtime(args.runtime)
    from mac_trial import Trial

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    assets = verify(args.data, args.weights, args.features)
    with closing(TrainingData(args.data, args.features, args.limit, args.seed)) as data:
        config = identity(args, data, assets, sources)
        with checkpoint.run_directory(args.output, config, args.resume):
            trial = Trial(args, data)
            if args.resume:
                checkpoint.restore(args.output, trial, config, args.resume)
            if trial.step >= args.steps:
                parser.error("target --steps must exceed the restored step")
            log(
                device=args.device,
                frozen=trial.frozen,
                trainable=trial.trainable,
                resumed=trial.step,
                sampler=data.identity,
            )
            # Each process keeps its own log, including interrupted attempts.
            with (args.output / f"metrics-{time.time_ns()}.jsonl").open(
                "x", buffering=1
            ) as out:
                while trial.step < args.steps:
                    start = time.monotonic()
                    metrics = trial.advance()
                    out.write(
                        log(**metrics, seconds=round(time.monotonic() - start, 3))
                        + "\n"
                    )
                    if trial.step % args.save_every == 0 or trial.step == args.steps:
                        log(checkpoint=checkpoint.save(args.output, trial, config))


if __name__ == "__main__":
    main()
