"""Separate query coverage from endpoint failures using only verified, completed train_dev traces."""

from collections import Counter
from functools import lru_cache
from pathlib import Path
import argparse
import gzip
import heapq
import json
import math
import os
from halfstop_storage import state_dir
from halfstop_diagnostics import transitions

from audit_ablation import trajectories
from fork_audit import panels
from pipeline import check, read, sha
from nearstop_plan import CONTROL as ANCHOR
from prefix_pairs import report
from halfstop_plan import CONTROL, ARMS, BEGIN, N, PARENT, validate


@lru_cache(maxsize=12)
def graph(data, name, digest):
    check(sha(data / name) == digest, "graph")
    raw = read(data / name)
    pos = {
        r["image_id"]: tuple(r["pose"][j] for j in (3, 7, 11))
        for r in raw
        if r["included"]
    }
    neighbors = {}
    for r in raw:
        if r["included"]:
            k = r["image_id"]
            neighbors[k] = {
                raw[j]["image_id"]: math.dist(pos[k], pos[raw[j]["image_id"]])
                for j, ok in enumerate(r["unobstructed"])
                if ok and raw[j]["included"]
            }
    check(
        all(k in neighbors[n] for k, v in neighbors.items() for n in v),
        "asymmetric connectivity",
    )
    return neighbors


def distances(adj, goal):
    todo = [(0.0, goal)]
    d = {goal: 0.0}
    while todo:
        length, k = heapq.heappop(todo)
        if length > d[k]:
            continue
        for v, edge in adj[k].items():
            val = length + edge
            if val < d.get(v, math.inf):
                d[v] = val
                heapq.heappush(todo, (val, v))
    return d


def classify(r, ref, d, adj):
    q = tuple(e["virtual_vp"] for e in r["events"] if e["event"] == "memory_forward")
    check(
        1 <= len(q) == r["counts"]["queries"] <= 15 and q[0] == ref[0], "query history"
    )
    end = r["paths"][-1][-1]
    check(
        math.isclose(d[end], r["score"]["ne"], abs_tol=1e-6)
        and int(d[end] < 3) == r["score"]["sr"],
        "physical endpoint",
    )
    near = any(d[v] < 3 for v in q)
    passed = any(d[v] < 3 for seg in r["paths"] for v in seg)
    neighbor = any(d[n] < 3 for v in q for n in adj[v])
    failure = d[end] >= 3
    # Adjacent is a graph property. It does not assert visibility or policy eligibility.
    result = dict(
        n=1,
        success=int(not failure),
        query_near=int(near),
        failed_after_near=int(failure and near),
        failed_never_near=int(failure and not near),
        failed_passed_physically=int(failure and passed),
        failed_never_near_at_limit=int(failure and not near and len(q) == 15),
        failed_never_near_adjacent=int(failure and not near and neighbor),
        failed_never_near_adjacent_short=int(
            failure and not near and neighbor and len(q) < 15
        ),
        failed_never_near_no_neighbor=int(failure and not near and not neighbor),
        failed_never_near_first_not_closer=int(
            failure and not near and len(q) > 1 and d[q[1]] >= d[q[0]] - 1e-6
        ),
        failed_after_exact_goal=int(failure and ref[-1] in q),
    )
    return q, result


def compare(a, b, keys):
    total = Counter()
    changes = {}
    for key in keys:
        prev, base = a[key]
        chain, obs = b[key]
        total.update(obs)
        if prev == chain:
            category = "same_queries"
        elif prev[: min(len(prev), len(chain))] == chain[: min(len(prev), len(chain))]:
            category = "shorter" if len(chain) < len(prev) else "longer"
        else:
            category = "first_move" if chain[1] != prev[1] else "later_move"
        delta = obs["success"] - base["success"]
        changes.setdefault(category, Counter()).update(
            n=1, recovered=int(delta == 1), lost=int(delta == -1)
        )
    check(
        total["failed_after_near"] + total["failed_never_near"] + total["success"]
        == len(keys),
        "partition",
    )
    return dict(counts=dict(total), vs_parent=changes)


def diagnosis(root, parent, fork):
    validate(root, fork, parent)
    data = Path(os.environ["X"]) / "datasets/R2R"
    paths = [
        ("start", fork / "scores" / f"anneal-{BEGIN:05d}", PARENT),
    ]
    last = Path(os.environ["AW"])
    baseline_records = read(last / "arms.json")
    for arm in ("router", "arrival"):
        paths.append(
            (arm, last / "scores" / f"{arm}-{N:05d}", baseline_records[arm]["sha256"])
        )
    paths.append(("anchor", Path(os.environ["CW"]) / "scores/anchor-00320", ANCHOR))
    paths.append(("nearstop",Path(os.environ["GW"])/"scores/nearstop-00320",CONTROL))
    paths.append(
        (
            "stoprank",
            Path(os.environ["DW"]) / "scores/stoprank-00320",
            read(Path(os.environ["DW"]) / "arms.json")["stoprank"]["sha256"],
        )
    )
    table = read(root / "development.json")
    for arm in ARMS:
        key = f"{arm}-{N:05d}"
        if key in table:
            entry = read(state_dir(root) / "runs" / arm / f"step-{N:05d}.json")
            check(
                entry["sha256"] == table[key]["sha256"],
                "different development candidate",
            )
            paths.append((arm, root / "scores" / key, entry["sha256"]))
    out = {}
    cache = {}
    for label, folder, digest in paths:
        dev = folder / "627/dev"
        panel, rows = trajectories(dev, digest)
        if label == "start":
            first = panel
            groups = panels(data, first, rows)
            (ann,) = [n for n in first["assets"] if n.startswith("annotations/")]
            refs = {
                (item["scan"], f"{item['path_id']}_{i}"): item["path"]
                for item in read(data / ann)
                for i in range(len(item["instr_encodings"]))
                if item["scan"] in first["by_scan"]
            }
        check(panel == first and list(rows) == groups["all"], "mismatched population")
        details = {}
        for part in sorted(dev.glob("part-*.json.gz")):
            for r in json.loads(gzip.decompress(part.read_bytes()))["rows"]:
                s = r["scan"]
                ref = refs[s, r["iid"]]
                name = f"connectivity_full/{s}_connectivity.json"
                adj = graph(data, name, first["assets"][name])
                idx = (s, ref[-1])
                if idx not in cache:
                    cache[idx] = distances(adj, ref[-1])
                details[s, r["index"], r["iid"]] = classify(r, ref, cache[idx], adj)
        if label == "start":
            baseline = details
        if label=="nearstop":
            full=details
        if label=="anchor":
            matched=details
        out[label] = dict(
            checkpoint=digest,
            identity=sha(dev / "identity.json"),
            groups={g: compare(baseline, details, keys) for g, keys in groups.items()},
        )
        if label in ARMS:
            out[label]["vs_nearstop"]={g:transitions(full,details,keys) for g,keys in groups.items()}
            out[label]["vs_anchor"]={g: transitions(matched,details,keys) for g,keys in groups.items()}
    return dict(
        split="train_dev", prefixes=report(out["halfstop"]["checkpoint"]), script=sha(Path(__file__)), order=627, batch=4, results=out
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for k in ("root", "parent", "fork"):
        parser.add_argument(k, type=Path)
    a = parser.parse_args()
    print(
        json.dumps(
            diagnosis(a.root.resolve(), a.parent.resolve(), a.fork.resolve()),
            indent=2,
            sort_keys=True,
        )
    )
