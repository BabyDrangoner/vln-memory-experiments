"""Wait on verified paired checkpoints. Select on train_dev only, then lock the policy."""

import argparse
import fcntl
from pathlib import Path
import subprocess
import sys
import time

from pipeline import ORDERS, SIZES, TEST, VAL, check, immutable, macro, read, save, sha
from train_arms import (
    ARMS,
    BASE,
    FIRST,
    LATER,
    TRAIN_FILES,
    digest_code,
    record,
    signal,
    train,
)

HERE = Path(__file__).resolve().parent
EVAL_FILES = ["assess.py", "eval_fixed.py", "study.py", "pipeline.py"]


def key(row):
    return row["sr"] + row["spl"], row["sr"], -row["step"], -ARMS.index(row["arm"])


def select(rows, extend):
    allowed = [
        r for r in rows if r["split"] == "dev" and r["n"] == 2890 and r["seed"] == 627
    ]
    check(len(allowed) == len(rows), "only complete development reports")
    if extend:
        check(
            {(r["arm"], r["step"]) for r in rows} == {(arm, FIRST) for arm in ARMS}
            and len(rows) == len(ARMS),
            "incomplete ablations",
        )
        allowed = [r for r in allowed if r["arm"] != "control"]
    else:
        check(len(allowed) == len(ARMS) + len(LATER), "incomplete final comparison")
    return max(allowed, key=key)


def wait_for_arm(root, arm):
    marker = root / "runs" / arm / f"step-{FIRST:05d}.json"
    while not marker.exists():
        if (root / "status.json").is_file():
            check(read(root / "status.json")["phase"] != "error", "training failed")
        with (root / "arms.lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                pass
            else:
                check(marker.exists(), "paired training stopped")
        time.sleep(8)


def dev_identity(root, arm, step):
    d = root / "scores" / f"{arm}-{step:05d}" / "627" / "dev"
    return read(d / "identity.json")


class Study:
    def __init__(self, root, parent):
        self.root, self.parent = root, parent
        self.lock = (root / "study.lock").open("a")
        fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        self.plan = read(root / "plan.json")
        check(
            self.plan["parent_sha256"] == BASE
            and self.plan["train_code"] == digest_code(TRAIN_FILES),
            "plan mismatch",
        )
        check(sha(root / "paper.json") == self.plan["ref_sha"], "paper baseline")
        self.eval_source = digest_code(EVAL_FILES)
        check(
            self.eval_source["eval_fixed.py"]
            == "e1e663c2b762c259ee9c7efbc8459515570e987e67f8a3881ce2aa136a84e72f",
            "deployed evaluator changed",
        )
        immutable(root / "eval-source.json", self.eval_source)
        self.scores = {}

    def grade(self, arm, step, split, order=627):
        root = self.root
        check(
            digest_code(EVAL_FILES) == self.eval_source,
            "evaluation code changed mid-run",
        )
        info = record(root, arm, step)
        d = root / "scores" / f"{arm}-{step:05d}" / str(order) / split
        if (root / "arms.json").exists():
            signal(root, "evaluate", arm=arm, step=step, split=split, order=order)
        print("grade", arm, step, split, order, flush=True)
        log = root / "logs" / f"eval-{arm}-{step:05d}-{order}-{split}.log"
        with log.open("a") as f:
            subprocess.run(
                [
                    sys.executable,
                    "-u",
                    HERE / "assess.py",
                    root,
                    arm,
                    str(step),
                    split,
                    str(order),
                ],
                stdout=f,
                stderr=subprocess.STDOUT,
                check=True,
            )
        row = read(d / "metrics.json")
        ident = read(d / "identity.json")
        check(
            row["identity"] == sha(d / "identity.json")
            and ident["backbone"]["checkpoint_sha256"] == info["sha256"],
            "score identity",
        )
        check(
            row["batch"] == 4
            and row["n"] == SIZES[split]
            and row["split"] == split
            and row["seed"] == order,
            "eval protocol",
        )
        if split == "dev":
            ref = dev_identity(self.parent, "adapt", 40000)
            for k in (
                "assets",
                "order_sha256",
                "decoder",
                "batch",
                "sources",
                "roster_sha256",
                "by_scan",
            ):
                check(ident[k] == ref[k], f"unmatched development {k}")
            self.scores[f"{arm}-{step:05d}"] = dict(
                row, arm=arm, step=step, sha256=info["sha256"]
            )
            save(root / "development.json", self.scores)
        return row

    def run(self):
        root = self.root
        for arm in ARMS:
            wait_for_arm(root, arm)
            self.grade(arm, FIRST, "dev")
        check((root / "arms.json").is_file(), "missing arm manifest")
        choice = select(list(self.scores.values()), True)
        arm = choice["arm"]
        immutable(
            root / "ablation.json",
            dict(
                results=self.scores,
                extend=arm,
                parent=BASE,
                rule="SR + SPL on full train_dev, then SR, earliest step, then arm order",
            ),
        )
        for step in LATER:
            train(root, self.parent, arm, step)
            self.grade(arm, step, "dev")
        signal(root, "selection")
        choice = select(list(self.scores.values()), False)
        arm = choice["arm"]
        step = choice["step"]
        chosen = dict(
            arm=arm,
            step=step,
            sha256=choice["sha256"],
            dev_sha256=sha(root / "development.json"),
            plan_sha256=sha(root / "plan.json"),
            evaluation_sha256=sha(root / "eval-source.json"),
        )
        immutable(root / "selection.json", chosen)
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
        signal(root, "complete", arm=arm, step=step, comparison=result["comparison"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("parent", type=Path)
    a = p.parse_args()
    study = Study(a.root.resolve(), a.parent.resolve())
    try:
        study.run()
    except BaseException as exc:
        save(study.root / "study-error.json", dict(error=str(exc), time=time.time()))
        if (study.root / "arms.json").exists():
            signal(study.root, "error", error=str(exc))
        raise
