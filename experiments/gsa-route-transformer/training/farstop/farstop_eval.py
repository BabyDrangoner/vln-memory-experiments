"""Read fixed-shape student weights. Formal splits require a verified dev winner."""

import argparse
import fcntl
import json
import os
from farstop_storage import state_dir
import time
from pathlib import Path

from pipeline import ORDERS, SIZES, TEST, VAL, check, read, sha
from farstop_plan import (
    ARMS,
    BEGIN,
    CONTROL,
    N,
    PARENT,
    SCORERS,
    TARGET,
    digest,
    record,
    select,
    validate,
)


def decision(root, fork):
    rows = read(root / "development.json")
    check(
        set(rows) == {f"{arm}-{N:05d}" for arm in (*ARMS, "control")},
        "incomplete table",
    )
    check(rows[f"control-{N:05d}"]["sha256"] == CONTROL, "control identity")
    incumbent = read(fork / "development.json")[f"anneal-{BEGIN:05d}"]
    candidates = []
    for arm in ARMS:
        key = f"{arm}-{N:05d}"
        path = root / "scores" / key / "627/dev"
        rec = read(root / "arms.json")[arm]
        row = dict(read(path / "metrics.json"), arm=arm, step=N, sha256=rec["sha256"])
        check(
            row == rows[key]
            and row["identity"] == sha(path / "identity.json")
            and read(path / "identity.json")["backbone"]["checkpoint_sha256"]
            == row["sha256"],
            "unverified development row",
        )
        candidates.append(row)
    winner = select(candidates, incumbent)
    if winner is None:
        return None
    return dict(
        arm=winner["arm"],
        step=N,
        sha256=winner["sha256"],
        dev_sha256=sha(root / "development.json"),
        plan_sha256=sha(root / "plan.json"),
        evaluation_sha256=sha(root / "eval-source.json"),
        paired_sha256=sha(root / "paired-dev.json"),
        arms_sha256=sha(root / "arms.json"),
    )


def authorize(root, fork, arm, checksum, split, order):
    check(arm in ARMS, "unknown candidate")
    if split == "dev":
        check(order == 627, "dev order")
        return
    check(split in VAL + TEST and order in ORDERS, "unregistered request")
    choice = read(root / "selection.json")
    check(
        (choice["arm"], choice["step"], choice["sha256"]) == (arm, N, checksum)
        and choice == decision(root, fork),
        "not the locked dev winner",
    )
    check(
        read(fork / "status.json")["phase"] == "complete", "earlier evaluation active"
    )


def assess(root, parent, fork, arm, split, order):
    import torch
    from eval_fixed import evaluate
    from refit import restore_policy

    validate(root, fork, parent)
    check(read(root / "eval-source.json") == digest(SCORERS), "evaluation drift")
    rec = record(root, arm)
    authorize(root, fork, arm, rec["sha256"], split, order)
    if split != "dev":
        from preserve_study import completed_goal

        for prev in (parent, fork):
            check(
                read(prev / "status.json")["phase"] == "complete"
                and not completed_goal(prev),
                "earlier report active or goal met",
            )
    path = state_dir(root) / "runs" / arm
    from arrival_state import unpack

    ck = unpack(fork, path / rec["file"], rec["sha256"])
    cfg = read(path / "config.json")
    check(
        ck["arm"] == cfg["arm"] == arm
        and ck["step"] == N
        and ck["parent"] == cfg["parent"] == PARENT,
        "weight identity",
    )
    check(
        ck["config"] == cfg
        and cfg["plan"] == sha(root / "plan.json")
        and cfg["teacher"] == PARENT
        and cfg["temperature"] == 2.0
        and cfg["anchor_weight"] == 1.0
        and cfg["hard_far_weight"] == 0.25 and cfg["hard_far_max_t"]==13 and cfg["move_stop_target_scale"]==0.5 and cfg["teacher_dropout"] == 0.4 and cfg["soft_stop_radius_m"]==3.0 and cfg["soft_stop_temperature"]==1.0
        and cfg["student_dropout"] == 0.4
        and cfg["independent_history"] is False
        and cfg["base"] == read(fork / "runs/anneal/config.json")
        and cfg["assets"] == sha(Path(os.environ["X"]) / "gsa-data.json"),
        "configuration",
    )
    check(
        ck["scheduler_step"] == 1536 + TARGET
        and ck["trained_steps"] == 40000 + 1536 + TARGET
        and ck["effect_totals"] == rec["effect_totals"],
        "incomplete state",
    )
    check(
        sum(t.numel() for t in ck["router"].values()) == 1864129
        and len(ck["router"]) == 81
        and sum(t.numel() for t in ck["encoder"].values()) == 96978434,
        "changed model",
    )
    torch.cuda.set_per_process_memory_fraction(0.28)
    ex, net = restore_policy(ck)
    del ck
    dest = root / "scores" / f"{arm}-{N:05d}" / str(order) / split
    label = dict(arm=arm, step=N, split=split, order=order, checkpoint=rec["sha256"])
    with (root / "access.jsonl").open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        check(not (dest / "metrics.json").exists(), "duplicate evaluation")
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
    check(__debug__, "assertions required")
    p = argparse.ArgumentParser()
    for name in ("root", "parent", "fork"):
        p.add_argument(name, type=Path)
    p.add_argument("arm", choices=ARMS)
    p.add_argument("split", choices=["dev", *VAL, *TEST])
    p.add_argument("order", type=int)
    a = p.parse_args()
    assess(
        a.root.resolve(), a.parent.resolve(), a.fork.resolve(), a.arm, a.split, a.order
    )
