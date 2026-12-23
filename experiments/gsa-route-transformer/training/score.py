"""Verify a selected snapshot and evaluate it with original GSA rollout."""

import argparse
import fcntl
import json
import time
from pathlib import Path

import torch

from eval_fixed import evaluate
import gsa_eval as gsa
from refit import CONFIG, BASE, read, require, restore_policy, sha


def score(folder, branch, step, split, order=627):
    import refit

    ckdir = folder / "runs" / branch
    record = read(ckdir / f"step-{step:05d}.json")
    path = ckdir / record["file"]
    digest = record["sha256"]
    require(sha(path) == digest, "checkpoint SHA mismatch")
    ck = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    require(ck["branch"] == branch and ck["step"] == step, "checkpoint mismatch")
    require(ck["config"] == read(ckdir / "config.json"), "config mismatch")
    require(
        ck["config"]["base"] == BASE and ck["config"]["program"] == CONFIG, "recipe"
    )
    require(ck["config"]["source"] == sha(Path(refit.__file__)), "source")
    if split in gsa.SPLITS:
        selected = read(folder / "selection.json")
        require(
            (selected["branch"], selected["step"], selected["sha256"])
            == (branch, step, digest),
            "formal evaluation restricted to selected weights",
        )
        require(order in (627, 628, 629), "invalid evaluation order")
    out = folder / "scores" / f"{branch}-{step:05}" / str(order) / split
    ex, net = restore_policy(ck)
    del ck
    with (folder / "access.jsonl").open("a") as ledger:
        fcntl.flock(ledger, fcntl.LOCK_EX)
        line = dict(
            branch=branch, step=step, split=split, seed=order, checkpoint=digest
        )
        print(
            json.dumps(dict(line, event="start", time=time.time())),
            file=ledger,
            flush=True,
        )
        val = evaluate(ex, net, out, split, order, digest)
        print(
            json.dumps(dict(line, event="complete", time=time.time(), result=val)),
            file=ledger,
            flush=True,
        )
        print("result", json.dumps(val), flush=True)
    return val


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("branch")
    p.add_argument("step", type=int)
    p.add_argument("split", choices=["probe", "dev", *gsa.SPLITS])
    p.add_argument("--order", type=int, default=627)
    a = p.parse_args()
    torch.cuda.set_per_process_memory_fraction(0.32)
    score(a.root.resolve(), a.branch, a.step, a.split, a.order)
