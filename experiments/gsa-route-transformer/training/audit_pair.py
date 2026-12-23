"""Read-only paired audit of the two 512-update checkpoints and their held-out trajectories."""

import argparse
from collections import Counter
import gzip
import json
import math
from pathlib import Path
import statistics

from pipeline import check, read, sha


def rows(out):
    folder = out / "627/probe"
    meta = read(folder / "identity.json")
    id_hash = sha(folder / "identity.json")
    metrics = read(folder / "metrics.json")
    check(metrics["identity"] == id_hash, "metrics identity")
    result = {}
    for shard in sorted(folder.glob("part-*.json.gz")):
        check(
            shard.name == f"part-{len(result):08d}-{sha(shard)}.json.gz",
            "partial chunk or digest mismatch",
        )
        chunk = json.loads(gzip.decompress(shard.read_bytes()))
        check(chunk["identity"] == id_hash, "trajectory identity")
        for r in chunk["rows"]:
            k = r["scan"], r["index"], r["iid"]
            check(k not in result, "duplicate")
            result[k] = r["score"]
    check(
        len(result) == 192
        and sorted(Counter(s for s, i, j in result).values()) == [16] * 12,
        "panel",
    )
    for metric in ["sr", "spl", "ndtw", "tl", "ne"]:
        factor = 100 if metric in ("sr", "spl", "ndtw") else 1
        check(
            math.isclose(
                metrics[metric],
                factor * statistics.mean(v[metric] for v in result.values()),
                rel_tol=1e-6,
                abs_tol=1e-6,
            ),
            "aggregated " + metric,
        )
    return meta, metrics, result


def load_ck(base, branch):
    import torch

    folder = base / "runs" / branch
    rec = read(folder / "step-00512.json")
    path = folder / rec["file"]
    check(sha(path) == rec["sha256"], "checkpoint hash")
    state = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    check(state["step"] == 512 and state["branch"] == branch, "checkpoint step")
    check(
        state["parent"]
        == state["initial"]
        == read(base / "runs/shared/step-00256.json")["sha256"],
        "shared start",
    )
    return state, rec["sha256"]


def audit(base):
    import numpy as np

    a, h1 = load_ck(base, "frozen")
    b, h2 = load_ck(base, "adapt")
    check(a["config"] == b["config"], "different fit rules")
    check(not a["encoder"] and b["encoder"], "encoder update")
    check(len(a["router"]) == len(b["router"]) == 81, "unexpected policy")
    check(
        all(
            k in b["router"] and b["router"][k].shape == t.shape
            for k, t in a["router"].items()
        ),
        "router signature",
    )
    check(
        sum(t.numel() for t in b["encoder"].values()) == 75714818 + 21263616,
        "encoder counts",
    )
    for (i, x), (j, y) in zip(a["stream"], b["stream"], strict=True):
        check(i == j == 2048 and np.array_equal(x, y), "different training examples")
    x, m, r = rows(base / "scores/frozen-00512")
    y, n, s = rows(base / "scores/adapt-00512")
    for key in set(x) | set(y):
        if key not in ["backbone", "router_sha256"]:
            check(x[key] == y[key], "evaluation changed " + key)
    for key in set(x["backbone"]) | set(y["backbone"]):
        if key not in ["checkpoint_sha256", "encoder_sha256"]:
            check(
                x["backbone"][key] == y["backbone"][key],
                "encoder config changed " + key,
            )
    check(
        x["backbone"]["checkpoint_sha256"] == h1
        and y["backbone"]["checkpoint_sha256"] == h2,
        "weights",
    )
    check(
        x["backbone"]["encoder_sha256"] != y["backbone"]["encoder_sha256"],
        "tuning not applied",
    )
    check(list(r) == list(s), "different instructions")
    gains = sum(s[k]["sr"] > r[k]["sr"] for k in s)
    losses = sum(s[k]["sr"] < r[k]["sr"] for k in s)
    scenes = sorted({k[0] for k in s})
    changes = [
        sum(s[k]["sr"] - r[k]["sr"] for k in s if k[0] == scan) for scan in scenes
    ]
    return dict(
        parent=a["parent"],
        n=len(r),
        scenes=len(scenes),
        gains=gains,
        losses=losses,
        positive_scenes=sum(d > 0 for d in changes),
        negative_scenes=sum(d < 0 for d in changes),
        frozen={k: m[k] for k in ["sr", "spl", "ndtw"]},
        adapt={k: n[k] for k in ["sr", "spl", "ndtw"]},
        delta_pp={k: n[k] - m[k] for k in ["sr", "spl", "ndtw"]},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    print(json.dumps(audit(parser.parse_args().root), indent=2))
