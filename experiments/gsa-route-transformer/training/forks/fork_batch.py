"""Exclusive training queue, one 4060 job per arm. No evaluation data in this process."""

import argparse
import fcntl
from pathlib import Path
import shutil
import subprocess
import sys

from fork_plan import HERE, FIRST, PRIMARY, ENDS, lock_plan, verify_plan, record, notify
from pipeline import check, read, immutable, sha


def train(root, original, parent, arm, base, end):
    verify_plan(root, parent)
    directory = root / "runs" / arm
    if (directory / f"step-{end:05d}.json").is_file():
        chosen = record(root, arm, end)
        check(read(directory / "config.json")["base"] == base, "different intervention")
        return chosen
    for dest in (root, Path("/mnt/c"), Path("/mnt/d")):
        if dest.is_dir():
            check(
                shutil.disk_usage(dest).free > 6.3 * 1024**3,
                "insufficient space for a full checkpoint " + str(dest),
            )
    args = [
        sys.executable,
        "-u",
        HERE / "fork_training.py",
        root,
        original,
        parent,
        base,
        arm,
        str(end),
    ]
    start = 0
    if end == FIRST:
        check(not directory.exists(), "partial initial run, no silent restart")
    else:
        start = ENDS[ENDS.index(end) - 1]
        prev = record(root, arm, start)
        check(prev == read(directory / "latest.json"), "invalid checkpoint pointer")
        args += ["--resume-sha", prev["sha256"]]
    notify(root, "training", arm=arm, step=start, end=end, base=base)
    log = root / "logs" / f"fit-{arm}-{end:05}.log"
    with log.open("a") as f:
        subprocess.run(args, stdout=f, stderr=subprocess.STDOUT, check=True)
    return record(root, arm, end)


def main(root, original, parent):
    with (root / "arms.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        lock_plan(root, parent)
        immutable(root / "queue-source.json", {"fork_batch.py": sha(Path(__file__))})
        records = {}
        try:
            for arm in PRIMARY:
                records[arm] = train(root, original, parent, arm, arm, FIRST)
            immutable(root / "primary.json", records)
            notify(root, "evaluate", split="dev", order=627, step=FIRST)
        except BaseException as error:
            notify(root, "error", arm=arm, error=str(error))
            raise


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("root", "original", "parent"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    main(a.root.resolve(), a.original.resolve(), a.parent.resolve())
