"""Load only the original policy and the candidate's parameters, never a training pool or teacher."""

import argparse
import fcntl
import json
import time
from pathlib import Path

import torch

from eval_fixed import evaluate
from pipeline import SIZES, TEST, VAL, check, read, sha
from refit import restore_policy
from fork_plan import ARMS, BASE, record, digest, EVAL_FILES

HERE = Path(__file__).resolve().parent


def assess(root, arm, step, split, order):
    plan = read(root / "plan.json")
    check(read(root / "eval-source.json") == digest(EVAL_FILES), "evaluation drift")
    rec = record(root, arm, step)
    if split in TEST + VAL:
        choice = read(root / "selection.json")
        check(
            (choice["arm"], choice["step"], choice["sha256"])
            == (arm, step, rec["sha256"]),
            "not locked candidate",
        )
        check(
            choice["dev_sha256"] == sha(root / "development.json")
            and choice["plan_sha256"] == sha(root / "plan.json")
            and choice["evaluation_sha256"] == sha(root / "eval-source.json"),
            "changed selection",
        )
        check(order in plan["orders"], "unknown eval order")
    else:
        check(split == "dev" and order == 627, "dev order")
    path = root / "runs" / arm
    ck = torch.load(
        path / rec["file"], map_location="cpu", weights_only=False, mmap=True
    )
    check(
        ck["arm"] == arm and ck["step"] == step and ck["initial"] == BASE,
        "candidate mismatch",
    )
    check(
        ck["config"] == read(path / "config.json")
        and ck["config"]["plan"] == sha(root / "plan.json"),
        "config mismatch",
    )
    check(
        ck["config"]["source"] == plan["train_code"]
        and ck["scheduler_step"] == 1536 + step,
        "truncated state",
    )
    check(
        sum(t.numel() for t in ck["router"].values()) == 1864129
        and len(ck["router"]) == 81,
        "changed decision policy",
    )
    for name, checksum in ck["config"]["source"].items():
        check(
            plan["train_code"][name] == checksum == sha(HERE / name), "source mismatch"
        )
    # The model factory is identical to the 40k experiment. It does not read
    # checkpoint training-only entries, including the cross-instruction pool.
    ex, net = restore_policy(ck)
    del ck
    dest = root / "scores" / f"{arm}-{step:05d}" / str(order) / split
    label = dict(arm=arm, step=step, split=split, order=order, checkpoint=rec["sha256"])
    with (root / "access.jsonl").open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        print(
            json.dumps(dict(label, event="start", time=time.time())), file=f, flush=True
        )
        val = evaluate(ex, net, dest, split, order, rec["sha256"])
        check(
            val["n"] == SIZES[split] and val["identity"] == sha(dest / "identity.json"),
            "incomplete result",
        )
        print(
            json.dumps(dict(label, event="complete", time=time.time(), result=val)),
            file=f,
            flush=True,
        )
    print(json.dumps(val), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("arm", choices=ARMS)
    p.add_argument("step", type=int)
    p.add_argument("split", choices=list(SIZES))
    p.add_argument("order", type=int)
    a = p.parse_args()
    torch.cuda.set_per_process_memory_fraction(0.28)
    assess(a.root.resolve(), a.arm, a.step, a.split, a.order)
