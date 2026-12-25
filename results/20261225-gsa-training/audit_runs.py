"""Read-only audit of locked checkpoints and existing GSA-R2R evaluation shards.

Run with Python 3.11. Only aggregate statistics and digests leave the run directory.
No model loading, simulator calls or access-ledger writes.
"""

import argparse
from collections import Counter
import gzip
import hashlib
import json
from math import isclose
from pathlib import Path
import sys


def check(valid, message):
    if not valid:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def compact_hash(data):
    return hashlib.sha256(
        json.dumps(
            data,
            sort_keys=True,
            ensure_ascii=False,
            allow_nan=False,
            separators=(",", ":"),
        ).encode()
    ).hexdigest()


def verify(folder, row, checkpoint):
    identity = read(folder / "identity.json")
    key = sha(folder / "identity.json")
    check(key == row["identity"] and row == read(folder / "metrics.json"), folder)
    check(identity["backbone"]["checkpoint_sha256"] == checkpoint, "wrong checkpoint")
    check(
        all(row[k] == identity[k] for k in ("split", "seed", "n", "batch")),
        "identity mismatch",
    )
    counts = Counter()
    order = []
    totals = Counter()
    chunks = sorted(folder.glob("part-*.json.gz"))
    for path in chunks:
        check(path.name == f"part-{len(order):08d}-{sha(path)}.json.gz", path)
        part = json.loads(gzip.decompress(path.read_bytes()))
        check(
            part["identity"] == key
            and len(part["rows"]) == min(identity["chunk_size"], row["n"] - len(order)),
            path,
        )
        for sample in part["rows"]:
            order.append([sample[k] for k in ("slot", "scan", "index", "iid")])
            counts.update(sample["counts"])
            scores = sample["score"]
            check(scores["sr"] == int(scores["ne"] < 3), "success radius")
            totals.update(scores)
    check(
        len(order) == row["n"] and compact_hash(order) == identity["order_sha256"],
        "instruction schedule",
    )
    check(counts == Counter(row["counts"]), "interaction counts")
    for metric in ("sr", "spl", "ndtw", "tl", "ne"):
        value = totals[metric] / row["n"] * (1 if metric in ("tl", "ne") else 100)
        check(isclose(row[metric], value, abs_tol=1e-8), f"{folder} {metric}")
    return dict(
        identity=key,
        chunks=len(chunks),
        order_sha256=identity["order_sha256"],
        assets_sha256=compact_hash(identity["assets"]),
        success=int(totals["sr"]),
    )


def audit(root):
    selected = read(root / "selection.json")
    report = read(root / "reports.json")
    check(selected == report["choice"], "selection changed")
    arm = selected.get("arm", selected.get("branch"))
    step = selected["step"]
    checkpoint = sha(root / "runs" / arm / f"step-{step:05d}.pt")
    check(checkpoint == selected["sha256"], "checkpoint changed")
    verified = {}
    for seed, results in report["results"].items():
        for split, row in results.items():
            check(
                (row["batch"], row["seed"], row["split"]) == (4, int(seed), split),
                "protocol",
            )
            key = f"{seed}/{split}"
            verified[key] = verify(
                root / "scores" / f"{arm}-{step:05d}" / seed / split, row, checkpoint
            )
            print(root.name, key, file=sys.stderr, flush=True)
    return dict(
        checkpoint_sha256=checkpoint,
        files={
            k: sha(root / k)
            for k in (
                "access.jsonl",
                "development.json",
                "plan.json",
                "reports.json",
                "selection.json",
            )
        },
        verified=verified,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path, nargs="+")
    args = p.parse_args()
    print(json.dumps({r.name: audit(r) for r in args.root}, indent=2, sort_keys=True))
