"""Verify archived GSA-R2R records and reproduce the CSVs offline. Python 3.11+."""

import argparse
import csv
import hashlib
import io
import json
from math import isclose
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent
TRAIN = ROOT.parents[1] / "experiments/gsa-route-transformer/training"
ORDERS = ("627", "628", "629")
METRICS = ("sr", "spl", "ndtw", "tl", "ne")
SOURCES = {"opt": "adapt", "ablate": "combined", "forks": "anneal"}
START = {"opt": 0, "ablate": 40000, "forks": 41536}
FOLLOW = (
    "preserve",
    "arrival",
    "balance",
    "anchor",
    "stoprank",
    "clean",
    "scope",
    "nearstop",
    "halfstop",
)
PENDING = ("anneal", 320, "629", "Test_Non-residential_Basic")


def read(path):
    return json.loads((ROOT / path).read_bytes())


def sha(path):
    return hashlib.sha256((ROOT / path).read_bytes()).hexdigest()


def check(ok, context):
    if not ok:
        raise ValueError(context)


def close(a, b):
    check(isclose(a, b, rel_tol=0, abs_tol=1e-8), (a, b))


def ledger(folder):
    open_events, done = {}, {}
    for line in (ROOT / folder / "access.jsonl").read_text().splitlines():
        e = json.loads(line)
        k = (
            e.get("arm", e.get("branch")),
            e["step"],
            str(e.get("order", e.get("seed"))),
            e["split"],
        )
        if e["event"] == "start":
            check(k not in open_events and k not in done, k)
            open_events[k] = e["checkpoint"]
        else:
            check(e["event"] == "complete" and open_events.pop(k) == e["checkpoint"], k)
            done[k] = (e["checkpoint"], e["result"])
    check(set(open_events) == ({PENDING} if folder == "forks" else set()), folder)
    if open_events:
        check(
            open_events[PENDING] == read("forks/selection.json")["sha256"],
            "interrupted checkpoint",
        )
        p = read("forks/partial-629.json")
        check(0 < p["completed"] < p["total"] == 9000, "partial progress")
    return done


def macro(rows):
    return tuple(mean(rows[s][k] for s in TEST) for k in ("sr", "spl"))


def orders(tag, sets, checkpoint, raw=None):
    check(set(sets) == set(ORDERS), tag)
    finished = []
    for order in ORDERS:
        rows = sets[order]
        complete = tag != "anneal" or order != "629"
        expected = (
            set(TEST + VAL) if complete else set(VAL + ["Test_Residential_Basic"])
        )
        check(set(rows) == expected, (tag, order))
        for split in VAL + TEST:
            if split not in rows:
                continue
            row = rows[split]
            check(
                (row["split"], row["batch"], row["seed"], row["n"])
                == (split, 4, int(order), SIZES[split]),
                split,
            )
            successes = round(row["n"] * row["sr"] / 100)
            close(successes * 100 / row["n"], row["sr"])
            if raw is not None:
                item = raw["verified"][f"{order}/{split}"]
                check(
                    item["identity"] == row["identity"]
                    and successes == item["success"],
                    split,
                )
                panel = (item["assets_sha256"], item["order_sha256"])
                check(PANELS.setdefault((split, order), panel) == panel, "panel drift")
            SCORES.append(
                [
                    tag,
                    order,
                    split,
                    int(complete),
                    row["n"],
                    successes,
                    *[row[m] for m in METRICS],
                    checkpoint,
                    row["identity"],
                ]
            )
        if complete:
            pair = macro(rows)
            finished.append(pair)
            SUMMARY.append([tag, order, *pair])
    averages = tuple(mean(col) for col in zip(*finished))
    SUMMARY.append([tag, "mean_" + str(len(finished)) + "_orders", *averages])
    print(f"{tag:<10} {len(finished)}/3   SR {averages[0]:.4f}   SPL {averages[1]:.4f}")
    return averages


def development(stage, data, done, selected, pairs=None, parent=None):
    for name, row in sorted(data.items()):
        if row.get("arm") == "control" and stage in FOLLOW:
            check(
                row["sha256"] in SEEN and SEEN[row["sha256"]] == row["identity"], name
            )
            continue
        if stage == "opt":
            arm, step = name.split("-")
            step = int(step)
        else:
            arm, step = row["arm"], row["step"]
        digest, result = done.pop((arm, step, "627", "dev"))
        check(
            all(row[k] == v for k, v in result.items())
            and row.get("sha256", digest) == digest,
            name,
        )
        check(
            (row["n"], row["seed"], row["batch"], row["split"])
            == (2890, 627, 4, "dev"),
            name,
        )
        check(digest not in SEEN, "duplicated dev score")
        SEEN[digest] = row["identity"]
        recovered = lost = ""
        if pairs:
            check(pairs["parent"] == parent["sha256"], name)
            stats = pairs["results"][name]
            check(stats["sha256"] == digest, name)
            all_rows = stats["vs_parent"]["all"]
            recovered, lost = all_rows["recovered"], all_rows["lost"]
            close(row["sr"] - parent["sr"], 100 * (recovered - lost) / 2890)
            close(row["spl"] - parent["spl"], all_rows["spl_pp"])
        DEV.append(
            [
                stage,
                arm,
                step,
                START.get(stage, 41856) + step,
                int(digest == selected),
                *[row[m] for m in METRICS],
                recovered,
                lost,
                digest,
                row["identity"],
            ]
        )


def run():
    available = {
        (p.name, sha(p))
        for p in TRAIN.rglob("*")
        if p.is_file() and p.suffix in (".py", ".sh")
    }
    for name, item in read("storage-sources.json").items():
        available.add((Path(name).name, item["runtime_sha256"]))
        check(sha(TRAIN / name) == item["published_sha256"], name)
    ref = read("paper.json")["memoir"]
    for i, value in enumerate((63.525, 58.5125)):
        close(mean(ref[s][i] for s in TEST), value)
    frozen = read("frozen-40k.json")
    seed627 = read("../20261224-gsa-route-transformer/evaluation.json")
    ck = frozen["checkpoint_sha256"]
    check(
        frozen["complete"]
        and frozen["chosen"] == 40000
        and ck
        == seed627["checkpoint_sha256"]
        == frozen["validation"]["40000"]["sha256"],
        "frozen",
    )
    check(
        sha("frozen-40k.json")
        == "f378f5d81461877e907da473ce578723805f492b6c9510e40cbc91b994c329c6",
        "historical archive",
    )
    check(set(frozen["reports"]) == set(TEST + VAL), "frozen panel")
    for split, rows in frozen["reports"].items():
        check(rows["627"] == seed627["reports"][split]["627"], split)
    orders(
        "frozen",
        {k: {s: rows[k] for s, rows in frozen["reports"].items()} for k in ORDERS},
        ck,
    )
    audit = read("audit.json")
    parent = None
    for stage, arm in SOURCES.items():

        def load(key):
            return read(f"{stage}/{key}.json")

        raw = next(v for k, v in audit.items() if k.startswith(f"gsa-rt-{stage}-"))
        for k, h in raw["files"].items():
            check(sha(f"{stage}/{k}") == h, k)
        plan, report, choice = load("plan"), load("reports"), load("selection")
        ck = choice["sha256"]
        step = choice["step"]
        check(
            choice == report["choice"]
            and ck == raw["checkpoint_sha256"] == load(f"step-{step:05d}")["sha256"],
            stage,
        )
        check(
            choice["dev_sha256"] == sha(f"{stage}/development.json")
            and choice["plan_sha256"] == sha(f"{stage}/plan.json"),
            stage,
        )
        check(
            plan.get("ref_sha", plan.get("reference_sha")) == sha("paper.json"), stage
        )
        sources = plan.get("train_code", plan.get("code")).copy()
        if stage != "opt":
            check(plan["parent_sha256"] == parent["sha256"], stage)
            check(
                sha(f"{stage}/eval-source.json") == choice["evaluation_sha256"], stage
            )
            sources.update(load("eval-source"))
        for source, h in sources.items():
            check((source, h) in available, source)
        done = ledger(stage)
        data = load("development")
        if stage == "opt":
            data = {f"adapt-{int(k):05d}": v for k, v in data.items()}
            data.update(
                {f"{a}-00512": load("dev-pair")[a] for a in ("adapt", "frozen")}
            )
            check(
                {k[:2] for k in done if k[3] == "probe"}
                == {("shared", 256), ("adapt", 512), ("frozen", 512)},
                "probes",
            )
            done = {k: v for k, v in done.items() if k[3] != "probe"}
        winner = data[f"{arm}-{step:05d}"]
        eligible = [
            v
            for k, v in data.items()
            if stage != "opt"
            or k.startswith("adapt-")
            and int(k.split("-")[1]) in plan["candidates"]
        ]
        check(
            winner["sr"] + winner["spl"] == max(r["sr"] + r["spl"] for r in eligible),
            "selection rule",
        )
        if stage == "forks":
            check(
                winner["sr"] >= parent["sr"]
                and winner["sr"] + winner["spl"] > parent["sr"] + parent["spl"],
                stage,
            )
            check(
                load(f"step-{step:05d}")["config_sha256"] == sha("forks/config.json"),
                "forks config",
            )
        if stage == "ablate":
            check(
                load("parent-dev") == read("opt/development.json")["40000"],
                "inherited development score",
            )
        development(
            stage,
            data,
            done,
            ck,
            load("paired-dev") if stage == "forks" else None,
            parent,
        )
        check(SEEN[ck] == winner["identity"], stage)
        parent = dict(winner, sha256=ck)
        check(len(raw["verified"]) == len(done), stage)
        for order, rows in report["results"].items():
            for split, row in rows.items():
                check(done.pop((arm, step, order, split)) == (ck, row), split)
        check(not done, stage)
        avg = orders(arm, report["results"], ck, raw)
        for metric, value in zip(("sr", "spl"), avg):
            close(value, report["comparison"]["macro8"][metric])
    for stage in (*FOLLOW, "farstop"):
        d = read(f"dev/{stage}/study.json")
        plan = d["plan"]
        check(plan["parent_sha256"] == parent["sha256"], stage)
        for section in (
            "inherited",
            "inherited_sources",
            "source",
            "train_code",
            "evaluator",
            "audit",
        ):
            sources = plan.get(section, {})
            if isinstance(sources, dict):
                for name, h in sources.items():
                    if name.endswith(".py"):
                        check((name, h) in available, (stage, name))
        if "fit_audit" in plan:
            check(plan["fit_audit"] == sha("dev/nearstop/fit-audit.json"), stage)
        if "prefix_pairs" in plan:
            check(plan["prefix_pairs"] == sha("dev/halfstop/prefix-prior.json"), stage)
        if stage == "farstop":
            check(
                "development" not in d
                and not (ROOT / "dev/farstop/access.jsonl").exists(),
                stage,
            )
            continue
        original = (
            json.dumps(d["development"], indent=2, sort_keys=True, allow_nan=False)
            + "\n"
        ).encode()
        check(hashlib.sha256(original).hexdigest() == d["development_sha256"], stage)
        for arm, rec in d["checkpoints"].items():
            row = d["development"][f"{arm}-{rec['step']:05d}"]
            check(row["sha256"] == rec["sha256"], stage)
            check(
                row["sr"] < parent["sr"]
                or row["sr"] + row["spl"] <= parent["sr"] + parent["spl"],
                stage,
            )
        done = ledger(f"dev/{stage}")
        check(d["retained"]["incumbent"] == parent, stage)
        check(d["retained"]["dev_sha256"] == d["development_sha256"], stage)
        development(stage, d["development"], done, None, d["paired-dev"], parent)
        check(not done, stage)
    check(
        "development" not in read("dev/farstop/study.json"), "unexpected farstop result"
    )
    check((len(SCORES), len(DEV)) == (125, 37), "coverage")


def render(name, header, data):
    buf = io.StringIO()
    csv.writer(buf, lineterminator="\n").writerows([header, *data])
    dest = ROOT / name
    if args.write:
        dest.write_bytes(buf.getvalue().encode())
    else:
        check(dest.read_bytes() == buf.getvalue().encode(), name)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true", help="Regenerate verified CSVs")
    args = p.parse_args()
    SIZES = read("opt/plan.json")["expected"]
    TEST = [s for s in read("paper.json")["memoir"] if s.startswith("Test_")]
    VAL = sorted(s for s in SIZES if s.startswith("Validation_"))
    check(len(TEST) == 8 and len(VAL) == 3, "groups")
    SCORES, DEV, SUMMARY = [], [], []
    PANELS, SEEN = {}, {}
    run()
    render(
        "metrics.csv",
        [
            "model",
            "order",
            "split",
            "complete_order",
            "n",
            "successes",
            *METRICS,
            "checkpoint_sha256",
            "identity",
        ],
        SCORES,
    )
    render("test-macro8.csv", ["model", "order", "sr", "spl"], SUMMARY)
    render(
        "train-dev.csv",
        [
            "study",
            "arm",
            "step",
            "total_steps",
            "selected",
            *METRICS,
            "recovered_vs_parent",
            "lost_vs_parent",
            "checkpoint_sha256",
            "identity",
        ],
        DEV,
    )
    print("Checked 125 formal split records and 37 distinct full train_dev runs")
