"""Verify the public seed-627 snapshot without weights or simulator access."""

import argparse
import csv
import hashlib
import io
import json
import math
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
SEED = 627
METRICS = ("sr", "spl", "ndtw", "tl", "ne")
BASIC = (
    "Test_Residential_Basic",
    "Test_Non-residential_Basic",
    "Test_Non-residential_Scene",
)
USERS = tuple(
    "Test_Residential_User_" + name
    for name in ("child", "keith", "moira", "rachel", "sheldon")
)
VAL = tuple(split.replace("Test_", "Validation_") for split in BASIC)
SPLITS = VAL + BASIC + USERS


def load(name):
    return json.loads((HERE / name).read_bytes())


def sha(data):
    return hashlib.sha256(data).hexdigest()


def check_config(e):
    config = load("config.json")
    move = load("migration.json")
    plan = e["plan"]
    assert config["revision"] == move["source_revision"]
    assert config["data_manifest"] == sha((HERE / "gsa-data.json").read_bytes())
    assert config["seed"] == plan["training_seed"] == SEED
    assert config["batch"] == plan["batch"] == 4
    assert move["parent"]["step"] == move["migrated"]["step"] == 12000
    assert move["changed_config"] == ["pretrained.device_name"]
    assert move["to_gpu"] == config["pretrained"]["device_name"]
    for key, digest in config["source"].items():
        assert move["source_hashes"]["src/" + key] == digest
    assert set(plan["expected"]) == set(SPLITS) == set(e["reports"])
    assert plan["eval_seeds"] == [627, 628, 629]
    assert set(e["validation"]) == {str(s) for s in plan["candidates"]}
    for run in e["validation"].values():
        row = run["metrics"]
        assert row["n"] == 9000 and row["split"] == VAL[0] and row["seed"] == SEED
        assert math.isclose(run["score"], row["sr"] + row["spl"])
    best = max(plan["candidates"], key=lambda s: e["validation"][str(s)]["score"])
    assert best == e["chosen"] == 40000
    assert e["validation"][str(best)]["sha256"] == e["checkpoint_sha256"]
    assert e["validation"][str(best)]["metrics"] == e["reports"][VAL[0]][str(SEED)]
    with (HERE / "training.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert [int(row["step"]) for row in rows] == [1, 2, 5, 10] + list(
        range(50, 40001, 50)
    )
    assert all(
        float(a["elapsed"]) < float(b["elapsed"]) for a, b in zip(rows, rows[1:])
    )
    assert all(math.isfinite(float(value)) for row in rows for value in row.values())


def check_scores(e):
    records = [
        json.loads(line) for line in (HERE / "audit.jsonl").read_text().splitlines()
    ]
    audit = {r["split"]: r for r in records}
    assert len(records) == len(audit) == len(SPLITS)
    ids = load("identities.json")
    assert set(ids) == set(SPLITS)
    assert len({x["router_sha256"] for x in ids.values()}) == 1
    data = load("gsa-data.json")["hashes"]
    cfg = load("config.json")
    scores = {}
    for split in SPLITS:
        assert set(e["reports"][split]) == {str(SEED)}
        r = e["reports"][split][str(SEED)]
        ident = ids[split]
        a = audit[split]
        key = sha(
            json.dumps(
                ident, sort_keys=True, separators=(",", ":"), ensure_ascii=False
            ).encode()
        )
        assert key == r["identity"] == a["identity"], split
        assert ident["backbone"] == cfg["pretrained"]
        assert ident["decoder"] == e["plan"]["decoder"]
        assert ident["limit"] == 0 and ident["batch"] == r["batch"] == 4
        for path, h in ident["assets"].items():
            if path != "connectivity_full/scans.txt":
                assert data[path] == h, path
        assert r["split"] == ident["split"] == split
        assert ident["seed"] == r["seed"] == a["seed"] == SEED
        assert a["checkpoint_sha256"] == e["checkpoint_sha256"]
        assert (
            a["n"]
            == r["n"]
            == e["plan"]["expected"][split]
            == ident["n"]
            == ident["total"]
        )
        assert 0 <= r["spl"] <= r["sr"] <= 100 and 0 <= r["ndtw"] <= 100
        assert math.isclose(a["counts"]["success"] * 100 / r["n"], r["sr"])
        for metric in METRICS:
            assert math.isclose(
                r[metric], a["metrics"][metric], rel_tol=1e-6, abs_tol=1e-6
            ), (split, metric)
        if split in VAL:
            c = a["counts"]
            assert c["success"] + c["failed"] == r["n"]
            assert c["failed"] == c["never_entered_3m"] + c["entered_3m_but_left"]
        scores[split] = r
    assert sum(scores[k]["n"] for k in VAL) == 21000
    assert sum(scores[k]["n"] for k in BASIC + USERS) == 95400
    return scores, audit


def compare(rows, audit):
    paper = load("paper.json")
    assert tuple(paper["metrics"]) == METRICS
    ref = paper["memoir"]
    out = io.StringIO()
    w = csv.writer(out, lineterminator="\n")
    w.writerow(
        ["split", "seed", "n", "successes", *METRICS]
        + ["memoir_" + m for m in METRICS]
        + ["delta_" + m for m in METRICS]
    )
    for k in SPLITS:
        r = rows[k]
        v = [r[m] for m in METRICS]
        baseline = ref.get(k, [])
        pad = [""] * (len(v) - len(baseline))
        w.writerow(
            [k, SEED, r["n"], audit[k]["counts"]["success"]]
            + [f"{x:.6f}" for x in v]
            + baseline
            + pad
            + [f"{x - y:+.6f}" for x, y in zip(v, baseline)]
            + pad
        )
    return out.getvalue()


def main():
    if not __debug__:
        raise RuntimeError("Verification requires Python assertions")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--write",
        action="store_true",
        help="Regenerate metrics.csv from the verified inputs",
    )
    args = parser.parse_args()
    e = load("evaluation.json")
    check_config(e)
    rows, audit = check_scores(e)
    csv_text = compare(rows, audit)
    if args.write:
        (HERE / "metrics.csv").write_text(csv_text)
    assert csv_text == (HERE / "metrics.csv").read_text()
    ref = load("paper.json")["memoir"]
    for name, group in [("Basic + Scene", BASIC), ("User", USERS)]:
        base = (
            ref["User"]
            if group == USERS
            else [statistics.mean(ref[k][i] for k in group) for i in range(3)]
        )
        for i, metric in enumerate(METRICS[: len(base)]):
            avg = statistics.mean(rows[k][metric] for k in group)
            print(
                name,
                metric,
                f"{avg:.2f}",
                f"Memoir {base[i]:.2f}",
                f"delta {avg - base[i]:+.2f}",
            )
    print("Checked 11 groups, 116,400 instructions, seed 627")


if __name__ == "__main__":
    main()
