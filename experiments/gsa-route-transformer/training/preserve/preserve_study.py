"""Compare two continuations to a matched historical control. Freeze before reporting."""

import argparse
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from audit_ablation import trajectories
from fork_audit import panels, group_report
from pipeline import ORDERS, SIZES, TEST, VAL, check, immutable, macro, read, save, sha
from preserve_eval import authorize, decision
from preserve_plan import (
    ARMS,
    BEGIN,
    CONTROL,
    HERE,
    N,
    PARENT,
    SCORERS,
    TARGET,
    budget,
    digest,
    record,
    validate,
)
from train_arms import signal


def wait_training(root, marker):
    while not marker.exists():
        check(read(root / "status.json")["phase"] != "error", "training failed")
        with (root / "training.lock").open("a") as handle:
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                pass
            else:
                check(marker.exists(), "no active writer for " + str(marker))
        time.sleep(10)


def completed_goal(folder):
    # Read only the already completed stop flag, never a score for tuning.
    status = read(folder / "status.json")
    if status["phase"] != "complete":
        return False
    summary = status["comparison"]
    check(summary["n_orders"] == len(ORDERS), "incomplete predecessor")
    return summary["macro8"]["above_both"]


def prior_dev(fork, step, sha256):
    key = f"anneal-{step:05d}"
    row = read(fork / "development.json")[key]
    path = fork / "scores" / key / "627/dev"
    check(
        row
        == dict(read(path / "metrics.json"), arm="anneal", step=step, sha256=sha256),
        "previous grade",
    )
    panel, scores = trajectories(path, sha256)
    return row, panel, scores


def check_ledger(root, arm, split, order, checksum, row):
    with (root / "access.jsonl").open() as f:
        events = [json.loads(line) for line in f]
    done = [
        r
        for r in events
        if (r["event"], r["arm"], r["split"], r["order"])
        == ("complete", arm, split, order)
    ]
    check(
        len(done) == 1
        and done[0]["result"] == row
        and done[0]["checkpoint"] == checksum,
        "missing or duplicate completion",
    )


def wait_resources(root):
    while True:
        check(
            shutil.disk_usage(root).free > 1.6 * 1024**3
            and shutil.disk_usage("/mnt/g").free > 6.3 * 1024**3
            and shutil.disk_usage("/mnt/e").free > 1024**3,
            "low disk",
        )
        check(
            read(root / "status.json")["phase"] != "error"
            or (root / "arms.json").exists(),
            "training failed",
        )
        free = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            text=True,
        )
        if int(free.splitlines()[0]) >= 2380:
            return
        time.sleep(30)


class Study:
    def __init__(self, root, parent, fork):
        self.root, self.parent, self.fork = root, parent, fork
        self.lock = (root / "study.lock").open("a")
        fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        validate(root, fork, parent)
        self.source = digest(SCORERS)
        immutable(root / "eval-source.json", self.source)
        self.incumbent, self.panel, self.base = prior_dev(fork, BEGIN, PARENT)
        ref, panel, self.control = prior_dev(fork, TARGET, CONTROL)
        check(
            panel == self.panel and list(self.base) == list(self.control),
            "unmatched control",
        )
        self.groups = panels(Path(os.environ["X"]) / "datasets/R2R", panel, self.base)
        self.scores = {}
        self.pairs = {}
        self.update(
            dict(ref, arm="control", step=N, source_arm="anneal", source_step=TARGET),
            self.control,
        )

    def update(self, row, scores):
        name = f"{row['arm']}-{N:05d}"
        self.scores[name] = row
        entry = self.pairs[name] = dict(sha256=row["sha256"])
        for key, ref in [("vs_parent", self.base), ("vs_control", self.control)]:
            entry[key] = {
                label: group_report(ref, scores, keys)
                for label, keys in self.groups.items()
            }
        print(name, entry["vs_parent"]["all"], flush=True)
        for filename, content in [
            ("development.json", self.scores),
            (
                "paired-dev.json",
                dict(parent=PARENT, control=CONTROL, results=self.pairs),
            ),
        ]:
            path = self.root / filename
            if path.exists():
                old = read(path)
                old_rows = old["results"] if filename == "paired-dev.json" else old
                new_rows = self.pairs if filename == "paired-dev.json" else self.scores
                check(
                    all(
                        old_rows[k] == new_rows[k]
                        for k in old_rows.keys() & new_rows.keys()
                    ),
                    "changed prior score",
                )
                if len(old_rows) >= len(new_rows):
                    check(new_rows.keys() <= old_rows.keys(), "resume order")
                    if len(old_rows) == len(new_rows):
                        check(old == content, "cached table changed")
                    continue
            check(not (self.root / "selection.json").exists(), "locked table")
            save(path, content)

    def grade(self, arm, split="dev", order=627):
        root = self.root
        validate(root, self.fork, self.parent)
        check(
            self.source == digest(SCORERS) == read(root / "eval-source.json"),
            "code changed",
        )
        ck = record(root, arm)
        authorize(root, self.fork, arm, ck["sha256"], split, order)
        key = f"{arm}-{N:05d}"
        dest = root / "scores" / key / str(order) / split
        if not (dest / "metrics.json").exists():
            wait_resources(root)
            if (root / "arms.json").exists():
                signal(root, "evaluate", arm=arm, step=N, split=split, order=order)
            log = root / "logs" / f"eval-{key}-{order}-{split}.log"
            print("grade", key, order, split, flush=True)
            with log.open("a") as f:
                subprocess.run(
                    [
                        sys.executable,
                        "-u",
                        HERE / "preserve_eval.py",
                        root,
                        self.parent,
                        self.fork,
                        arm,
                        split,
                        str(order),
                    ],
                    stdout=f,
                    stderr=subprocess.STDOUT,
                    check=True,
                )
        row = read(dest / "metrics.json")
        check_ledger(root, arm, split, order, ck["sha256"], row)
        check(
            row["identity"] == sha(dest / "identity.json")
            and read(dest / "identity.json")["backbone"]["checkpoint_sha256"]
            == ck["sha256"],
            "score provenance",
        )
        check(
            (row["batch"], row["n"], row["split"], row["seed"])
            == (4, SIZES[split], split, order),
            "protocol",
        )
        if split == "dev":
            panel, after = trajectories(dest, ck["sha256"])
            check(
                panel == self.panel and list(self.base) == list(after),
                "dev order changed",
            )
            self.update(dict(row, arm=arm, step=N, sha256=ck["sha256"]), after)
        return row

    def run(self):
        root = self.root
        if read(root / "status.json")["phase"] in ("complete", "hold"):
            return
        if not (root / "selection.json").exists():
            budget(root, 0)
        # Give the new trainer time to allocate optimizer and gradient buffers.
        wait_training(root, root / "runs" / ARMS[1] / "progress.json")
        self.grade(ARMS[0])
        wait_training(root, root / "arms.json")
        self.grade(ARMS[1])
        check(
            read(root / "arms.json") == {a: record(root, a) for a in ARMS},
            "training inventory",
        )
        chosen = decision(root, self.fork)
        if chosen is None:
            immutable(
                root / "retained.json",
                dict(
                    incumbent=self.incumbent, dev_sha256=sha(root / "development.json")
                ),
            )
            signal(root, "hold", incumbent=self.incumbent)
            return
        immutable(root / "selection.json", chosen)
        arm = chosen["arm"]
        while True:
            if any(completed_goal(p) for p in (self.parent, self.fork)):
                signal(root, "hold", reason="earlier locked run reached both targets")
                return
            phases = [
                read(p / "status.json")["phase"] for p in (self.parent, self.fork)
            ]
            check("error" not in phases, "check earlier evaluation")
            if phases == ["complete", "complete"]:
                break
            signal(root, "waiting", arm=arm, step=N)
            time.sleep(120)
        path = root / "reports.json"
        result = read(path) if path.exists() else dict(choice=chosen, results={})
        check(result["choice"] == chosen, "mixed report")
        if not result["results"]:
            budget(root, 0)
        complete = []
        ref = read(root / "paper.json")["memoir"]
        for order in ORDERS:
            rows = result["results"].setdefault(str(order), {})
            for split in VAL + TEST:
                row = self.grade(arm, split, order)
                if split in rows:
                    check(rows[split] == row, "changed score")
                else:
                    rows[split] = row
                    save(path, result)
            complete.append(rows)
            if len(complete) >= result.get("comparison", {}).get("n_orders", 0):
                result["comparison"] = macro(complete, ref)
                save(path, result)
        signal(root, "complete", arm=arm, step=N, comparison=result["comparison"])


if __name__ == "__main__":
    check(__debug__, "assertions required")
    p = argparse.ArgumentParser()
    for name in ("root", "parent", "fork"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    study = Study(args.root.resolve(), args.parent.resolve(), args.fork.resolve())
    try:
        study.run()
    except BaseException as exc:
        save(study.root / "study-error.json", dict(error=str(exc), time=time.time()))
        if (study.root / "arms.json").exists():
            signal(study.root, "error", error=str(exc))
        raise
