"""Compare one new trial with a fixed Router baseline. Report only a locked train_dev winner."""

import argparse
import fcntl
import os
from pathlib import Path
import subprocess
import sys
import time

from audit_ablation import trajectories
from fork_audit import panels, group_report
from pipeline import ORDERS, SIZES, TEST, VAL, check, immutable, macro, read, save, sha
from scope_eval import authorize, decision
from scope_plan import (
    ARMS,
    BEGIN,
    CONTROL,
    HERE,
    N,
    PARENT,
    SCORERS,
    budget,
    digest,
    record,
    validate,
)
from train_arms import signal


from preserve_study import (
    wait_training,
    completed_goal,
    prior_dev,
    check_ledger,
    wait_resources,
)


class Study:
    def __init__(self, root, parent, fork):
        self.root, self.parent, self.fork = root, parent, fork
        self.lock = (root / "study.lock").open("a")
        fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        validate(root, fork, parent)
        self.source = digest(SCORERS)
        immutable(root / "eval-source.json", self.source)
        self.incumbent, self.panel, self.base = prior_dev(fork, BEGIN, PARENT)
        self.groups = panels(
            Path(os.environ["X"]) / "datasets/R2R", self.panel, self.base
        )
        self.scores = {}
        self.pairs = {}

        last = Path(os.environ["EW"])
        tag = f"clean-{N:05d}"
        ref = read(last / "development.json")[tag]
        folder = last / "scores" / tag / "627/dev"
        check(
            ref
            == dict(
                read(folder / "metrics.json"), arm="clean", step=N, sha256=CONTROL
            ),
            "control provenance",
        )
        panel, self.control = trajectories(folder, CONTROL)
        check(
            panel == self.panel and list(self.control) == list(self.base),
            "control panel",
        )
        # Reuse the fixed noisy arm for an additional paired breakdown only.
        from anchor_plan import ARMS as noisy_arms
        from clean_plan import CONTROL as noisy_sha
        check(noisy_arms==("anchor",),"unexpected noisy control")
        anchor_dir=Path(os.environ["CW"])/"scores/anchor-00320/627/dev"
        anchor_panel,self.noisy=trajectories(anchor_dir,noisy_sha)
        check(anchor_panel==self.panel and list(self.noisy)==list(self.base), "noisy control panel")
        self.control_sha = CONTROL
        self.update(dict(ref, arm="control", source_arm="clean"), self.control)

    def update(self, row, scores):
        name = f"{row['arm']}-{N:05d}"
        self.scores[name] = row
        entry = self.pairs[name] = dict(sha256=row["sha256"])
        for key, ref in [("vs_parent", self.base), ("vs_control", self.control), ("vs_anchor",self.noisy)]:
            entry[key] = {
                label: group_report(ref, scores, keys)
                for label, keys in self.groups.items()
            }
        print(name, entry["vs_parent"]["all"], flush=True)
        for filename, content in [
            ("development.json", self.scores),
            (
                "paired-dev.json",
                dict(parent=PARENT, control=self.control_sha, results=self.pairs),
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
                        HERE / "scope_eval.py",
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
        wait_training(root, root / "arms.json")
        self.grade(ARMS[0])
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
