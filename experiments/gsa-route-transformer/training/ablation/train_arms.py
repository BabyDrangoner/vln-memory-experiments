"""Only start a fresh arm in an empty directory, or reuse a completed verified arm."""

import argparse
import datetime
import fcntl
from pathlib import Path
import subprocess
import sys
from pipeline import read, sha, check, immutable, save

HERE = Path(__file__).resolve().parent
ARMS = ("control", "kd", "memory", "staged", "combined")
FIRST = 256
LATER = (1536, 4096, 8192)
BASE = "83a99771bb23c6a63bfc8beae4c4aa356c2ed3cf07f075c82201a8d60057fa7b"
TRAIN_FILES = [
    "refit.py",
    "continue_train.py",
    "teacher.py",
    "tour_train.py",
    "train_arms.py",
    "pipeline.py",
]


def signal(folder, phase, **fields):
    msg = dict(
        phase=phase, time=datetime.datetime.now().astimezone().isoformat(), **fields
    )
    save(folder / "status.json", msg)
    print(msg, flush=True)


def digest_code(files):
    return {name: sha(HERE / name) for name in files}


def record(folder, arm, step):
    path = folder / "runs" / arm
    info = read(path / f"step-{step:05d}.json")
    check(
        info["arm"] == arm and info["step"] == step and info["initial"] == BASE,
        "wrong arm",
    )
    check(info["sha256"] == sha(path / info["file"]), "checkpoint changed")
    return info


def train(folder, parent, arm, end):
    code = read(folder / "plan.json")["train_code"]
    check(digest_code(TRAIN_FILES) == code, "source drift")
    path = folder / "runs" / arm
    if (path / f"step-{end:05}.json").exists():
        return record(folder, arm, end)
    args = [
        sys.executable,
        "-u",
        HERE / "continue_train.py",
        folder,
        parent,
        arm,
        str(end),
    ]
    start = 0
    if end == FIRST:
        check(not path.exists(), "In-progress arm: no implicit restart")
    else:
        start = (FIRST, *LATER)[LATER.index(end)]
        prev = record(folder, arm, start)
        check(prev == read(path / "latest.json"), "unexpected resume state")
        args.extend(["--resume-sha", prev["sha256"]])
    signal(folder, "training", arm=arm, step=start, end=end)
    with (folder / "logs" / f"fit-{arm}-{end:05d}.log").open("a") as f:
        subprocess.run(args, stdout=f, stderr=subprocess.STDOUT, check=True)
    return record(folder, arm, end)


def main(folder, parent):
    lock = (folder / "arms.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    check(read(parent / "selection.json")["sha256"] == BASE, "incorrect 40k branch")
    cfg = dict(
        source_revision="9f85a1e24de775d9bf35cea56a256959ed9560e0",
        parent_sha256=BASE,
        train_code=digest_code(TRAIN_FILES),
        arms=list(ARMS),
        steps=FIRST,
        extend=list(LATER),
        data="same inherited train_fit across all arms, 49 houses; no dev memory",
        fit="4 teacher and 4 sampled trajectories; incremental steps after 40k",
        selection="Full train_dev (2890) SR + SPL, highest of four interventions continues. "
        "After extension choose highest of all new runs. Break ties by SR, earlier step, arm order. "
        "No use of formal metrics.",
        comparison="Test eight-split macro SR and SPL must both exceed Memoir. Also report per-group gaps.",
        orders=[627, 628, 629],
        batch=4,
        ref_sha=sha(folder / "paper.json"),
    )
    immutable(folder / "plan.json", cfg)
    records = {}
    try:
        for arm in ARMS:
            records[arm] = train(folder, parent, arm, FIRST)
        immutable(folder / "arms.json", records)
        signal(folder, "evaluate", split="dev", step=FIRST, order=627)
    except BaseException as error:
        signal(folder, "error", arm=arm, error=str(error))
        raise


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("parent", type=Path)
    a = p.parse_args()
    main(a.root.resolve(), a.parent.resolve())
