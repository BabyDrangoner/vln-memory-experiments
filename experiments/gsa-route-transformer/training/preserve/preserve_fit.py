"""Exact continuation of the selected optimizer with two training-only interventions."""

import argparse
from collections import Counter
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch

from continue_train import lr, weights
from fork_training import ForkTrial
from preserve_plan import (
    ARMS,
    BEGIN,
    HERE,
    LR_FACTOR,
    N,
    PARENT,
    TARGET,
    WINDOW,
    budget,
    previous,
    record,
    validate,
)
from pipeline import check, immutable, read, save, sha
from refit import save_rng
from tour_train import TourMemory
from train_arms import signal


def scale_step(opt, args, kwargs):
    # The inherited trainer recomputes the cosine schedule at every update.
    for group in opt.param_groups:
        group["lr"] *= LR_FACTOR


def confirm_match(ck, control):
    check(
        ck["scheduler_step"] == control["scheduler_step"] == 1536 + TARGET, "scheduler"
    )
    for group in ("encoder", "router"):

        def spec(state):
            return {k: (tuple(v.shape), v.dtype) for k, v in state[group].items()}

        check(spec(ck) == spec(control), "changed model signature")
    for (a, p), (b, q) in zip(ck["stream"], control["stream"], strict=True):
        check(a == b and np.array_equal(p, q), "changed training examples")
    x, y = ck["optimizer"], control["optimizer"]
    check(x["state"].keys() == y["state"].keys(), "missing optimizer state")
    for i, e in x["state"].items():
        check(e["step"].item() == y["state"][i]["step"].item(), "unmatched optimizer")
    for u, v in zip(x["param_groups"], y["param_groups"], strict=True):
        check(
            u["name"] == v["name"] and u["lr"] == v["lr"] * LR_FACTOR, "learning rate"
        )


def snapshot(root, arm, job, config, control, elapsed):
    out = root / "runs" / arm
    job.check_state()
    check(
        job.step == TARGET
        and job.result["states"] == job.result["mem_queries"]
        and job.result["hard_rows"] > 0,
        "intervention",
    )
    check(
        job.result["examples"] == 8 * N
        and job.result["tour_resets"]
        == (0 if arm == "slow" else (N - 1) // WINDOW + 1),
        "training budget",
    )
    budget(root, len(ARMS) - ARMS.index(arm))
    state = job.model.state_dict()
    ck = dict(
        config=config,
        branch="adapt",
        arm=arm,
        parent=PARENT,
        step=N,
        scheduler_step=1536 + job.step,
        trained_steps=40000 + 1536 + job.step,
        elapsed=elapsed,
        counts=job.counts,
        router=job.net.state_dict(),
        encoder={n: state[n] for n in job.names},
        optimizer=job.opt.state_dict(),
        memory=job.memory.state_dict(),
        effect_totals=dict(job.result),
        fork_sampler=None,
        **save_rng(job.learner, job.action_rng),
    )
    path = out / f"step-{N:05d}.pt"
    temp = path.with_suffix(".partial")
    check(not path.exists(), "completed checkpoint")
    with temp.open("xb") as fp:
        torch.save(ck, fp)
        fp.flush()
        os.fsync(fp.fileno())
    h = sha(temp)
    obj = weights(temp, h)
    check(
        obj["config"] == config and obj["effect_totals"] == dict(job.result), "readback"
    )
    check(torch.equal(obj["action_rng"], job.action_rng.get_state()), "action RNG")
    bank = TourMemory(job.fit)
    bank.load_state_dict(obj["memory"])
    check(bank.clock == 1536 + TARGET, "memory clock")
    confirm_match(obj, control)
    temp.rename(path)
    meta = dict(
        arm=arm,
        step=N,
        parent=PARENT,
        sha256=h,
        file=path.name,
        bytes=path.stat().st_size,
        config_sha256=sha(out / "config.json"),
        elapsed=elapsed,
        effect_totals=dict(job.result),
    )
    immutable(path.with_suffix(".json"), meta)
    immutable(out / "latest.json", meta)
    print("verified", meta, flush=True)


def fit(root, original, parent, fork, arm):
    validate(root, fork, parent)
    budget(root, len(ARMS) - ARMS.index(arm))
    control = weights(*previous(fork, TARGET))
    job = ForkTrial(
        fork, original, parent, "anneal", "ranking", resume=previous(fork, BEGIN)
    )
    check(
        job.step == BEGIN and job.memory.clock == 1536 + BEGIN and job.parent == PARENT,
        "restore wrong step",
    )
    check(
        job.config == control["config"] == read(fork / "runs/anneal/config.json"),
        "prior configuration",
    )
    check(
        job.sampler is None
        and job.options
        == dict(dense=False, ranking=True, rescue=False, tour=False, anneal=True),
        "wrong method",
    )
    print("restored", job.parent, job.step, job.memory.clock, job.counts, flush=True)
    job.opt.register_step_pre_hook(scale_step)
    job.result = Counter()
    out = root / "runs" / arm
    out.mkdir()
    config = dict(
        arm=arm,
        plan=sha(root / "plan.json"),
        parent=PARENT,
        base=job.config,
        factor=LR_FACTOR,
        memory_period=WINDOW if arm == "both" else None,
        starting_step=41856,
        inherited_config=sha(fork / "runs/anneal/config.json"),
        assets=sha(Path(os.environ["X"]) / "gsa-data.json"),
    )
    immutable(out / "config.json", config)
    start = time.monotonic()
    window = Counter()
    last = 0
    for step in range(1, N + 1):
        if arm == "both" and (step - 1) % WINDOW == 0:
            job.memory = TourMemory(job.fit)
            job.memory.clock = 1536 + job.step
            job.result["tour_resets"] += 1
        info = job.advance()
        check(job.step == BEGIN + step and info["kd_weight"] == 0, "KD schedule")
        for group in job.opt.param_groups:
            check(
                group["lr"] == LR_FACTOR * lr(1536 + job.step, group["name"]),
                "incorrect optimizer rate",
            )
        window.update(info)
        if step in (1, 5, 10, N) or step % 20 == 0:
            dt = time.monotonic() - start
            data = {k: round(v / (step - last), 7) for k, v in window.items()}
            data.update(
                step=step,
                arm=arm,
                elapsed=dt,
                sec_per_step=dt / step,
                hit_rate=window["mem_hits"] / window["mem_queries"],
                lr={g["name"]: g["lr"] for g in job.opt.param_groups},
                trainable=sum(job.counts.values()),
                gpu_mb=round(torch.cuda.max_memory_allocated() / 2**20, 1),
                total_steps=41856 + step,
                resets=job.result["tour_resets"],
            )
            with (out / "train.jsonl").open("a") as fp:
                print(json.dumps(data, allow_nan=False), file=fp)
            save(out / "progress.json", data)
            print(data, flush=True)
            window.clear()
            last = step
    snapshot(root, arm, job, config, control, time.monotonic() - start)


def queue(root, original, parent, fork):
    with (root / "training.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        validate(root, fork, parent, create=True)
        try:
            done = {}
            for arm in ARMS:
                out = root / "runs" / arm
                if not (out / f"step-{N:05d}.json").is_file():
                    check(not out.exists(), "interrupted initial arm, no restart")
                    budget(root, len(ARMS) - len(done))
                    signal(root, "training", arm=arm, step=0, end=N)
                    with (root / "logs" / f"fit-{arm}-{N:05d}.log").open("a") as f:
                        subprocess.run(
                            [
                                sys.executable,
                                "-u",
                                HERE / "preserve_fit.py",
                                root,
                                original,
                                parent,
                                fork,
                                "--arm",
                                arm,
                            ],
                            stdout=f,
                            stderr=subprocess.STDOUT,
                            check=True,
                        )
                done[arm] = record(root, arm)
            immutable(root / "arms.json", done)
            signal(root, "evaluate", arm=arm, step=N, split="dev", order=627)
        except BaseException as e:
            signal(root, "error", arm=arm, error=str(e))
            raise


if __name__ == "__main__":
    check(__debug__, "assertions required")
    p = argparse.ArgumentParser()
    for name in ("root", "original", "parent", "fork"):
        p.add_argument(name, type=Path)
    p.add_argument("--arm", choices=ARMS)
    args = p.parse_args()
    inputs = [
        getattr(args, k).resolve() for k in ("root", "original", "parent", "fork")
    ]
    if args.arm:
        torch.cuda.set_per_process_memory_fraction(0.65)
        fit(*inputs, args.arm)
    else:
        queue(*inputs)
