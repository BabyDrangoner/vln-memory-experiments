"""Continue the paired experiment. Training, train_dev selection and frozen reporting."""

import argparse
import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
CANDIDATES = [2000, 8000, 16000, 28000, 40000]
ORDERS = [627, 628, 629]
BASE_NAMES = ["Residential_Basic", "Non-residential_Basic", "Non-residential_Scene"]
VAL = ["Validation_" + s for s in BASE_NAMES]
TEST = ["Test_" + s for s in BASE_NAMES] + [
    "Test_Residential_User_" + s
    for s in ["child", "keith", "moira", "rachel", "sheldon"]
]
SIZES = dict(
    zip(VAL + TEST, [9000, 6000, 6000, 14400, 9000, 9000] + [12600] * 5, strict=True),
    dev=2890,
    probe=192,
)


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def save(path, value):
    tmp = path.with_suffix(".writing")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
    os.replace(tmp, path)


def immutable(path, value):
    if path.exists():
        check(read(path) == value, "locked experiment differs " + str(path))
    else:
        save(path, value)


def macro(reports, ref):
    # A complete order contributes once. Do not blend scores while splits are missing.
    means = {}
    for split in TEST:
        means[split] = [
            statistics.mean(row[split][k] for row in reports) for k in ("sr", "spl")
        ]

    def avg(src, names):
        return [statistics.mean(src[n][i] for n in names) for i in range(2)]

    def compare(vals, bench):
        return dict(
            sr=vals[0],
            spl=vals[1],
            memoir_sr=bench[0],
            memoir_spl=bench[1],
            sr_pp=vals[0] - bench[0],
            spl_pp=vals[1] - bench[1],
            above_both=vals[0] > bench[0] and vals[1] > bench[1],
        )

    groups = {k: compare(means[k], ref[k]) for k in TEST[:3]}
    groups["User"] = compare(avg(means, TEST[3:]), ref["User"])
    overall = compare(avg(means, TEST), avg(ref, TEST))
    return dict(
        n_orders=len(reports),
        macro8=overall,
        groups=groups,
        above_all_four=all(row["above_both"] for row in groups.values()),
        above_all_eight=all(compare(means[k], ref[k])["above_both"] for k in TEST),
        all_orders_finished=len(reports) == 3,
    )


class Study:
    def __init__(self, folder):
        self.base = folder
        self.lock = (folder / "pipeline.lock").open("a")
        fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        self.ref = read(folder / "paper.json")["memoir"]
        self.plan = dict(
            model="published GR-DUET B16 + Route Transformer",
            batch=4,
            orders=ORDERS,
            train_fit="49 houses, R2R and PREVALENT",
            dev="12 other houses, 2890 instructions",
            candidates=CANDIDATES,
            criterion="maximum dev SR+SPL, earliest tie",
            compare="Eight test groups weighted equally. Require gains on both SR and SPL. Also show all four groups.",
            expected=SIZES,
            code={
                p.name: sha(p)
                for p in [
                    HERE / f
                    for f in (
                        "refit.py",
                        "score.py",
                        "eval_fixed.py",
                        "pipeline.py",
                        "paired.sh",
                    )
                ]
            },
            reference_sha=sha(folder / "paper.json"),
        )
        immutable(folder / "plan.json", self.plan)
        self.phase = "initialize"

    def status(self, phase, **fields):
        self.phase = phase
        value = dict(
            phase=phase, time=datetime.datetime.now().astimezone().isoformat(), **fields
        )
        save(self.base / "status.json", value)
        print(json.dumps(value), flush=True)

    def call(self, name, *cmd):
        file = self.base / "logs" / (name + ".log")
        print("running", name, flush=True)
        with file.open("a") as f:
            subprocess.run(
                [sys.executable, "-u", *cmd],
                stdout=f,
                stderr=subprocess.STDOUT,
                check=True,
            )

    def snapshot(self, branch, step):
        folder = self.base / "runs" / branch
        rec = read(folder / f"step-{step:05d}.json")
        path = folder / rec["file"]
        check(
            rec["branch"] == branch
            and rec["step"] == step
            and sha(path) == rec["sha256"],
            "snapshot integrity",
        )
        return path, rec["sha256"]

    def score(self, branch, step, split, order=627):
        _, digest = self.snapshot(branch, step)
        self.status(
            "evaluate",
            branch=branch,
            step=step,
            split=split,
            order=order,
            checkpoint=digest,
        )
        self.call(
            f"eval-{branch}-{step:05d}-{order}-{split}",
            HERE / "score.py",
            self.base,
            branch,
            str(step),
            split,
            "--order",
            str(order),
        )
        folder = self.base / "scores" / f"{branch}-{step:05d}" / str(order) / split
        row = read(folder / "metrics.json")
        identity = folder / "identity.json"
        check(
            row["identity"] == sha(identity)
            and read(identity)["backbone"]["checkpoint_sha256"] == digest,
            "eval identity",
        )
        check(
            row["split"] == split
            and row["seed"] == order
            and row["n"] == SIZES[split]
            and row["batch"] == 4,
            "incomplete",
        )
        return row

    def run(self):
        self.status("paired")
        while True:
            state = (self.base / "pair.status").read_text().strip()
            if state == "complete":
                break
            check(state in ["shared", "frozen", "adapt"], f"pair failed {state}")
            runner = self.base / "pair.lock"
            with runner.open("a") as lock:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    pass
                else:
                    check(
                        (self.base / "pair.status").read_text().strip() == "complete",
                        "paired process stopped",
                    )
            time.sleep(8)
        _, fork = self.snapshot("shared", 256)
        for arm in ["frozen", "adapt"]:
            check(
                read(self.base / "runs" / arm / "step-00512.json")["parent"] == fork,
                "different fork",
            )
        paired = {b: self.score(b, 512, "probe") for b in ["frozen", "adapt"]}
        immutable(self.base / "pair.json", paired)
        dev = {}
        work = self.base / "runs/adapt"
        for end in CANDIDATES:
            last = read(work / "latest.json")
            if last["step"] < end:
                check(
                    last["step"] == ([512] + CANDIDATES)[CANDIDATES.index(end)],
                    "unexpected resume",
                )
                ck, digest = self.snapshot("adapt", last["step"])
                self.status(
                    "training",
                    branch="adapt",
                    start=last["step"],
                    end=end,
                    checkpoint=digest,
                )
                self.call(
                    f"fit-{end:05d}",
                    HERE / "refit.py",
                    "--branch",
                    "adapt",
                    "--out",
                    work,
                    "--resume",
                    ck,
                    "--sha",
                    digest,
                    "--end",
                    str(end),
                )
            dev[end] = self.score("adapt", end, "dev")
            save(self.base / "development.json", dev)
        best = max(CANDIDATES, key=lambda k: dev[k]["sr"] + dev[k]["spl"])
        _, digest = self.snapshot("adapt", best)
        choice = dict(
            step=best,
            branch="adapt",
            sha256=digest,
            dev_sha256=sha(self.base / "development.json"),
            plan_sha256=sha(self.base / "plan.json"),
        )
        immutable(self.base / "selection.json", choice)
        reports = []
        output = dict(choice=choice, results={})
        for order in ORDERS:
            result = output["results"][str(order)] = {}
            for split in VAL + TEST:
                result[split] = self.score("adapt", best, split, order)
                save(self.base / "reports.json", output)
            reports.append(result)
            output["comparison"] = macro(reports, self.ref)
            save(self.base / "reports.json", output)
        self.status("complete", comparison=output["comparison"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    job = Study(parser.parse_args().root.resolve())
    try:
        job.run()
    except BaseException as error:
        job.status("error", during=job.phase, error=str(error))
        raise
