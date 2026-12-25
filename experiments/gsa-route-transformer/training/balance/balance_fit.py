"""Only update Router parameters. Restore all other state from pinned checkpoint components."""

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
from balance_plan import ARMS, SEGMENTS, N, HERE, record, budget, validate
from arrival_state import unpack, checkpoint, names
from balance_trial import TerminalTrial
from preserve_plan import previous, BEGIN, PARENT
from pipeline import check, immutable, read, sha, save
from refit import load_rng, restore_models
from train_arms import signal


def restore(job, root, fork, arm, k, cfg):
    folder = root / "runs" / arm
    meta = record(root, arm, k)
    state = unpack(fork, folder / meta["file"], meta["sha256"])
    check(
        state["arm"] == arm
        and state["step"] == k
        and state["config"] == cfg
        and state["names"] == names(job),
        "resume identity",
    )
    restore_models(job.learner.ex, job.net, state)
    job.opt.load_state_dict(state["optimizer"])
    job.memory.load_state_dict(state["memory"])
    job.step = BEGIN + k
    job.result = Counter(state["effect_totals"])
    check(
        job.memory.clock == 1856 + k and job.result["examples"] == 8 * k,
        "resume progress",
    )
    job.idx = -1
    job.opt.zero_grad(set_to_none=True)
    load_rng(job.learner, job.action_rng, state)
    print("restored verified parts", PARENT, meta["sha256"], k, flush=True)
    return meta["elapsed"]


def fit(root, original, parent, fork, arm, resume):
    validate(root, fork, parent)
    job = TerminalTrial(
        fork, original, parent, "anneal", "ranking", resume=previous(fork, BEGIN)
    )
    check(
        job.parent == PARENT
        and job.step == BEGIN
        and job.memory.clock == 1856
        and job.sampler is None,
        "wrong start",
    )
    job.arrival_weight = 0.25
    job.move_ratio = 1.0 / 7.0 if arm == "balance" else 0.0
    job.result = Counter()
    out = root / "runs" / arm
    cfg = dict(
        arm=arm,
        parent=PARENT,
        base=job.config,
        plan=sha(root / "plan.json"),
        assets=sha(Path(os.environ["X"]) / "gsa-data.json"),
        names=names(job),
        arrival_weight=job.arrival_weight,
        move_ratio=job.move_ratio,
        encoder_frozen=True,
    )
    if resume:
        check(
            read(out / "config.json") == cfg
            and resume == record(root, arm, SEGMENTS[0])["sha256"],
            "explicit resume",
        )
        start = SEGMENTS[0]
        prior = restore(job, root, fork, arm, start, cfg)
    else:
        out.mkdir()
        immutable(out / "config.json", cfg)
        start = 0
        prior = 0.0
    stamp = time.monotonic()
    last = start
    window = Counter()
    for step in range(start + 1, N + 1):
        info = job.advance()
        check(job.step == BEGIN + step and job.memory.clock == 1856 + step, "step")
        window.update(info)
        dt = prior + time.monotonic() - stamp
        if step in (1, 5, 10) or step % 20 == 0:
            row = {k: round(v / (step - last), 7) for k, v in window.items()}
            row.update(
                step=step,
                arm=arm,
                elapsed=dt,
                sec_per_step=dt / step,
                hit_rate=window["mem_hits"] / window["mem_queries"],
                trainable=sum(job.counts.values()),
                gpu_mb=round(torch.cuda.max_memory_allocated() / 2**20, 1),
                lr={p["name"]: p["lr"] for p in job.opt.param_groups},
                total_steps=41856 + step,
            )
            with (out / "train.jsonl").open("a") as f:
                print(json.dumps(row, allow_nan=False), file=f)
            save(out / "progress.json", row)
            print(row, flush=True)
            last = step
            window.clear()
        if step in SEGMENTS:
            check(
                job.result["positive_stop"] > 0
                and job.result["negative_stop"] > 0
                and job.result["examples"] == 8 * step,
                "empty supervision",
            )
            check(
                job.result["states"] == job.result["mem_queries"]
                and job.result["hard_rows"] > 0,
                "coverage",
            )
            budget(root, 1)
            checkpoint(out, job, fork, cfg, dt)
            if step < N:
                restore(job, root, fork, arm, step, cfg)


def queue(root, original, parent, fork, resume):
    with (root / "training.lock").open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if resume:
            check((root / "plan.json").exists(), "missing experiment")
        validate(root, fork, parent, create=not resume)
        try:
            done = {}
            streams = None
            for arm in ARMS:
                out = root / "runs" / arm
                if not (out / f"step-{N:05d}.json").is_file():
                    cmd = [
                        sys.executable,
                        "-u",
                        HERE / "balance_fit.py",
                        root,
                        original,
                        parent,
                        fork,
                        "--arm",
                        arm,
                    ]
                    if out.exists():
                        check(
                            bool(resume)
                            and record(root, arm, SEGMENTS[0])["sha256"] == resume,
                            "explicit checkpoint SHA required",
                        )
                        cmd.extend(["--resume", resume])
                        resume = None
                    else:
                        check(not resume, "no strict checkpoint")
                    budget(root, 2 * (len(ARMS) - len(done)))
                    signal(root, "training", arm=arm, step=0, end=N)
                    with (root / "logs" / f"fit-{arm}-{N:05d}.log").open("a") as log:
                        subprocess.run(
                            cmd, check=True, stdout=log, stderr=subprocess.STDOUT
                        )
                done[arm] = record(root, arm)
                meta = done[arm]
                state = unpack(fork, out / meta["file"], meta["sha256"])
                check(
                    state["config"] == read(out / "config.json") and state["step"] == N,
                    "state identity",
                )
                if streams is not None:
                    for (a, u), (b, v) in zip(streams, state["stream"], strict=True):
                        check(a == b and np.array_equal(u, v), "training streams")
                streams = state["stream"]
            immutable(root / "arms.json", done)
            signal(root, "evaluate", arm=arm, step=N, split="dev", order=627)
        except BaseException as e:
            signal(root, "error", error=str(e))
            raise


if __name__ == "__main__":
    check(__debug__, "assertions")
    p = argparse.ArgumentParser()
    for key in ("root", "original", "parent", "fork"):
        p.add_argument(key, type=Path)
    p.add_argument("--arm", choices=ARMS)
    p.add_argument("--resume")
    a = p.parse_args()
    inputs = [getattr(a, k).resolve() for k in ("root", "original", "parent", "fork")]
    if a.arm:
        torch.cuda.set_per_process_memory_fraction(0.6)
        fit(*inputs, a.arm, a.resume)
    else:
        queue(*inputs, a.resume)
