"""Run from the GSA working directory. Audit existing completed rollouts without running the policy."""

import argparse
import gzip
import hashlib
import json
import math
import statistics
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

import networkx as nx

ROOT = Path(".")
D = ROOT / "datasets/R2R"


def read(p):
    return json.loads(p.read_bytes())


def sha(b):
    return hashlib.sha256(b).hexdigest()


summary = read(ROOT / "results/summary.json")
if not __debug__:
    raise RuntimeError("Run with assertions enabled")
step = summary["chosen"]
assert step in summary["plan"]["candidates"]
assert summary["checkpoint_sha256"] == sha(
    Path(f"runs/b16-627/iter-{step:05d}.pt").read_bytes()
)


def close(a, b):
    assert math.isclose(a, b, rel_tol=1e-6, abs_tol=1e-6), (a, b)


@lru_cache(maxsize=4)
def graph(scan):
    points = read(D / "connectivity_full" / (scan + "_connectivity.json"))
    g = nx.Graph()
    for p in points:
        if not p["included"]:
            continue
        for j, edge in enumerate(p["unobstructed"]):
            q = points[j]
            if edge and q["included"]:
                dist = math.sqrt(
                    sum((p["pose"][i] - q["pose"][i]) ** 2 for i in (3, 7, 11))
                )
                g.add_edge(p["image_id"], q["image_id"], weight=dist)
    return dict(nx.all_pairs_dijkstra_path_length(g, weight="weight"))


def score(path, ref, d):
    def length(nodes):
        return sum(d[x][y] for x, y in zip(nodes, nodes[1:]))

    ne = d[path[-1]][ref[-1]]
    sr = float(ne < 3)
    tl = length(path)
    gl = length(ref)
    spl = sr * gl / max(gl, tl, 0.01)
    a = [0.0] + [math.inf] * len(ref)
    for node in path:
        b = [math.inf]
        for j, goal in enumerate(ref):
            b.append(d[node][goal] + min(a[j], a[j + 1], b[-1]))
        a = b
    ndtw = math.exp(-a[-1] / (3 * len(ref)))
    return dict(sr=sr, spl=spl, tl=tl, ne=ne, ndtw=ndtw)


def audit(split, seed):
    metrics = summary["reports"][split][str(seed)]
    root = Path(f"results/iter-{step:05d}") / str(seed) / split
    meta = read(root / "identity.json")
    assert sha((root / "identity.json").read_bytes()) == metrics["identity"]
    assert (
        metrics == read(root / "metrics.json")
        and meta["n"] == metrics["n"] == summary["plan"]["expected"][split]
    )
    assert (
        meta["batch"] == metrics["batch"] == 4
        and meta["seed"] == seed
        and meta["split"] == split
    )
    for k, h in meta["assets"].items():
        assert sha((D / k).read_bytes()) == h, k
    (anno,) = [k for k in meta["assets"] if k.startswith("annotations/")]
    refs = {}
    for r in read(D / anno):
        for i in range(len(r["instr_encodings"])):
            refs[str(r["path_id"]) + "_" + str(i)] = (r["scan"], r["path"])
    assert len(refs) == meta["n"]
    n = 0
    counts = Counter()
    rates = defaultdict(list)
    for f in sorted(root.glob("part-*.json.gz")):
        blob = f.read_bytes()
        assert f.name == f"part-{n:08d}-{sha(blob)}.json.gz"
        chunk = json.loads(gzip.decompress(blob))
        assert chunk["identity"] == metrics["identity"]
        for row in chunk["rows"]:
            n += 1
            s, ref = refs.pop(row["iid"])
            assert s == row["scan"]
            path = [x for seg in row["paths"] for x in seg]
            assert path[0] == ref[0] and len(path) == 1 + row["counts"].get(
                "physical_edges", 0
            )
            d = graph(s)
            check = score(path, ref, d)
            for k, value in check.items():
                close(value, row["score"][k])
                rates[k].append(value)
            counts["success"] += int(check["sr"])
            if split.startswith("Validation") and not check["sr"]:
                counts["failed"] += 1
                if min(d[node][ref[-1]] for node in path) < 3:
                    counts["entered_3m_but_left"] += 1
                else:
                    counts["never_entered_3m"] += 1
                if len(path) == 1:
                    counts["failed_without_moving"] += 1
                if any(d[node][ref[-1]] < 3 for seg in row["virtual"] for node in seg):
                    counts["failed_with_virtual_route_near_goal"] += 1
    assert n == metrics["n"] and not refs
    agg = {
        k: statistics.mean(v) * (100 if k in ("sr", "spl", "ndtw") else 1)
        for k, v in rates.items()
    }
    for k, v in agg.items():
        close(v, metrics[k])
    return dict(
        split=split,
        seed=seed,
        checkpoint_sha256=summary["checkpoint_sha256"],
        identity=metrics["identity"],
        n=n,
        metrics=agg,
        counts=dict(counts),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--seed", type=int, default=627, choices=summary["plan"]["eval_seeds"]
    )
    parser.add_argument(
        "splits", nargs="*", help="Default: all 11 groups, in sorted order"
    )
    args = parser.parse_args()
    splits = args.splits or sorted(summary["plan"]["expected"])
    for split in splits:
        if str(args.seed) not in summary["reports"].get(split, {}):
            parser.error(f"{split}, seed {args.seed} has no complete report")
    for split in splits:
        print(json.dumps(audit(split, args.seed), sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
