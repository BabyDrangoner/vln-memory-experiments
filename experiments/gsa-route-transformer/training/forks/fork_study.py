"""Evaluate completed arms, continue on train_dev only, and queue one locked test suite."""

import argparse
import fcntl
from pathlib import Path
import subprocess
import sys
import time

from fork_batch import train
from fork_plan import (
    HERE,
    FIRST,
    ENDS,
    PRIMARY,
    SECOND,
    ARMS,
    BASE,
    EVAL_FILES,
    verify_plan,
    record,
    notify,
    choose,
    digest,
)
from pipeline import ORDERS, SIZES, TEST, VAL, check, immutable, macro, read, save, sha


def dev_id(root, arm, step):
    return read(root / "scores" / f"{arm}-{step:05d}" / "627/dev/identity.json")


def wait_primary(root, marker):
    while not marker.exists():
        check(read(root / "status.json")["phase"] != "error", "initial training failed")
        with (root / "arms.lock").open("a") as f:
            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                pass
            else:
                check(
                    marker.exists(), "training queue stopped before completing its arm"
                )
        time.sleep(8)


def sufficient_memory():
    free = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
        text=True,
    )
    return int(free.splitlines()[0]) >= 2280


class Study:
    def __init__(self, root, original, parent):
        self.root, self.original, self.parent = root, original, parent
        self.lock = (root / "study.lock").open("a")
        fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        verify_plan(root, parent)
        check(
            read(root / "queue-source.json") == digest(["fork_batch.py"]),
            "changed queue",
        )
        self.source = digest(EVAL_FILES)
        immutable(root / "eval-source.json", self.source)
        self.scores = {}
        self.incumbent = read(parent / "development.json")["combined-01536"]
        check(
            self.incumbent["sha256"] == BASE
            and self.incumbent["identity"]
            == sha(parent / "scores/combined-01536/627/dev/identity.json"),
            "prior score",
        )
        self.ref = dev_id(parent, "combined", 1536)

    def verify(self):
        verify_plan(self.root, self.parent)
        check(
            digest(EVAL_FILES) == self.source
            and read(self.root / "queue-source.json") == digest(["fork_batch.py"]),
            "code mismatch",
        )

    def grade(self, arm, step, split="dev", order=627):
        self.verify()
        root = self.root
        ck = record(root, arm, step)
        d = root / "scores" / f"{arm}-{step:05d}" / str(order) / split
        log = root / "logs" / f"eval-{arm}-{step:05d}-{order}-{split}.log"
        # A grading subprocess needs ~1.5 GiB. Defer if the two other jobs
        # leave little headroom. Retry a CUDA allocation failure only after the queue drains.
        while not sufficient_memory():
            time.sleep(20)
        for attempt in range(2):
            if (root / "primary.json").is_file():
                notify(root, "evaluate", arm=arm, step=step, split=split, order=order)
            print("grade", arm, step, split, order, flush=True)
            with log.open("a") as f:
                offset = f.tell()
                result = subprocess.run(
                    [
                        sys.executable,
                        "-u",
                        HERE / "fork_evaluate.py",
                        root,
                        arm,
                        str(step),
                        split,
                        str(order),
                    ],
                    stdout=f,
                    stderr=subprocess.STDOUT,
                )
            if result.returncode == 0:
                break
            if (
                attempt == 0
                and split == "dev"
                and "out of memory" in log.read_text()[offset:].lower()
            ):
                wait_primary(root, root / "primary.json")
                time.sleep(15)
                continue
            result.check_returncode()
        row = read(d / "metrics.json")
        ident = read(d / "identity.json")
        check(
            row["identity"] == sha(d / "identity.json")
            and ident["backbone"]["checkpoint_sha256"] == ck["sha256"],
            "score provenance",
        )
        check(
            (row["batch"], row["n"], row["split"], row["seed"])
            == (4, SIZES[split], split, order),
            "protocol",
        )
        if split == "dev":
            for k in (
                "assets",
                "order_sha256",
                "decoder",
                "batch",
                "sources",
                "roster_sha256",
                "by_scan",
            ):
                check(ident[k] == self.ref[k], "dev drift " + k)
            self.scores[f"{arm}-{step:05d}"] = dict(
                row, arm=arm, step=step, sha256=ck["sha256"]
            )
            save(root / "development.json", self.scores)
        return row

    def fit(self, arm, base, step):
        self.verify()
        train(self.root, self.original, self.parent, arm, base, step)
        self.grade(arm, step)

    def run(self):
        root = self.root
        for arm in PRIMARY:
            wait_primary(root, root / "runs" / arm / f"step-{FIRST:05d}.json")
            # Wait for the next trainer to allocate its full gradient and optimizer state.
            if arm != PRIMARY[-1] and not (root / "primary.json").exists():
                nxt = PRIMARY[PRIMARY.index(arm) + 1]
                wait_primary(root, root / "runs" / nxt / "progress.json")
            self.grade(arm, FIRST)
        wait_primary(root, root / "primary.json")
        first = {(arm, FIRST) for arm in PRIMARY}
        base = choose(list(self.scores.values()), first)["arm"]
        immutable(
            root / "first-round.json",
            dict(base=base, results=self.scores, incumbent=self.incumbent),
        )
        for arm in SECOND:
            self.fit(arm, base, FIRST)
        full = {(arm, FIRST) for arm in ARMS}
        arm = choose(list(self.scores.values()), full)["arm"]
        immutable(
            root / "ablation.json", dict(results=self.scores, extend=arm, base=base)
        )
        for step in ENDS[1:]:
            self.fit(arm, arm if arm in PRIMARY else base, step)
            full.add((arm, step))
        notify(root, "selection")
        candidate = choose(list(self.scores.values()), full, self.incumbent)
        if candidate is None:
            best = choose(list(self.scores.values()), full)
            immutable(
                root / "retained.json",
                dict(
                    incumbent=self.incumbent,
                    best_new=best,
                    dev_sha256=sha(root / "development.json"),
                ),
            )
            notify(
                root,
                "hold",
                arm=best["arm"],
                step=best["step"],
                best=best,
                incumbent=self.incumbent,
            )
            return
        arm, step = candidate["arm"], candidate["step"]
        chosen = dict(
            arm=arm,
            step=step,
            sha256=candidate["sha256"],
            dev_sha256=sha(root / "development.json"),
            plan_sha256=sha(root / "plan.json"),
            evaluation_sha256=sha(root / "eval-source.json"),
        )
        immutable(root / "selection.json", chosen)
        # Do not inspect previous test performance. Only the phase is required to share the GPU.
        while True:
            phase = read(self.parent / "status.json")["phase"]
            if phase in ("complete", "error"):
                break
            notify(root, "waiting", arm=arm, step=step)
            time.sleep(120)
        result = dict(choice=chosen, results={})
        complete = []
        ref = read(root / "paper.json")["memoir"]
        for order in ORDERS:
            order_rows = result["results"][str(order)] = {}
            for split in VAL + TEST:
                order_rows[split] = self.grade(arm, step, split, order)
                save(root / "reports.json", result)
            complete.append(order_rows)
            result["comparison"] = macro(complete, ref)
            save(root / "reports.json", result)
        notify(root, "complete", arm=arm, step=step, comparison=result["comparison"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("root", "original", "parent"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    study = Study(a.root.resolve(), a.original.resolve(), a.parent.resolve())
    try:
        study.run()
    except BaseException as error:
        save(study.root / "study-error.json", dict(error=str(error), time=time.time()))
        if (study.root / "primary.json").exists():
            notify(study.root, "error", error=str(error))
        raise
