"""Balanced full and short trials. Each entry uses a new process and the same origin."""

from pathlib import Path
import argparse
import json
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
SHORT = (
    "batch",
    "cache",
    "transfer",
    "dynamic",
    "policy",
    "replay",
    "kv",
    "throughput",
)
LONG = ("native", "script")


def schedule(k):
    if k == 1:
        order = LONG + SHORT
    elif k == 2:
        order = tuple(reversed(LONG)) + tuple(reversed(SHORT))
    elif k == 3:
        order = SHORT[4:] + LONG + SHORT[:4]
    else:
        raise ValueError(k)
    for layout in order:
        n = 320 if layout in LONG else 100
        yield (f"r{k}-{layout}", layout, n)


def measure(folder, layout, n, save):
    from restart import budget

    budget(folder.parent)
    args = [
        sys.executable,
        "-Bu",
        str(HERE / "bench.py"),
        str(folder),
        "--layout",
        layout,
        "--steps",
        str(n),
    ]
    if save:
        args.append("--save")
    log = folder.with_suffix(".log")
    with log.open("x") as f:
        print(time.strftime("%FT%T%z"), "start", folder.name, flush=True)
        cmd = [
            "nvidia-smi",
            "--query-gpu=timestamp,name,driver_version,temperature.gpu,clocks.sm,memory.used,power.draw",
            "--format=csv",
        ]
        subprocess.run(cmd, stdout=f, check=True)
        subprocess.run(args, stdout=f, stderr=subprocess.STDOUT, check=True)
        subprocess.run(cmd, stdout=f, check=True)
    r = json.loads((folder / "summary.json").read_bytes())
    print(
        folder.name,
        r["steps"],
        r["states"],
        round(r["ms_per_update"], 3),
        r["router"][:12],
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--round", type=int, choices=(1, 2, 3), required=True)
    p.add_argument(
        "--save-pair", action="store_true", help="Save both full-window checkpoints"
    )
    p.add_argument(
        "--only",
        choices=SHORT + LONG,
        nargs="+",
        help="Select entries explicitly for a new trial",
    )
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    jobs = [j for j in schedule(a.round) if not a.only or j[1] in a.only]
    if any(
        (a.output / name).exists() or (a.output / (name + ".log")).exists()
        for name, _, _ in jobs
    ):
        raise FileExistsError("pre-existing trial or log")
    for name, layout, n in jobs:
        measure(a.output / name, layout, n, a.save_pair and layout in LONG)
