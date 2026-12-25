"""Only use authenticated development shards. Count truncated query prefixes against the same fixed control."""

from collections import Counter
import gzip
import json
import os
from pathlib import Path

from audit_ablation import trajectories
from pipeline import check, read, sha
from nearstop_failures import classify, distances, graph
from nearstop_plan import CONTROL as ANCHOR

FULL = "0cce3bde88f813618f76d4effd78a6aa1048d2724dd550a7b84c18ce1416d499"


def extract(folder, arm, expected):
    base = Path(os.environ[folder])
    root = Path(os.environ["X"]) / "datasets/R2R"
    tag = arm + "-00320"
    p = base / "scores" / tag / "627/dev"
    row = read(base / "development.json")[tag]
    check(
        row["sha256"] == expected and row["identity"] == sha(p / "identity.json"),
        "registered score",
    )
    panel, rows = trajectories(p, expected)
    (ann,) = [n for n in panel["assets"] if n.startswith("annotations/")]
    check(sha(root / ann) == panel["assets"][ann] and panel["batch"] == 4, "train_dev")
    ref = {
        (item["scan"], f"{item['path_id']}_{i}"): item["path"]
        for item in read(root / ann)
        for i in range(len(item["instr_encodings"]))
        if item["scan"] in panel["by_scan"]
    }
    out = {}
    cache = {}
    for part in sorted(p.glob("part-*.json.gz")):
        for r in json.loads(gzip.decompress(part.read_bytes()))["rows"]:
            s = r["scan"]
            path = ref[s, r["iid"]]
            name = f"connectivity_full/{s}_connectivity.json"
            adj = graph(root, name, panel["assets"][name])
            key = (s, r["index"], r["iid"])
            goal = path[-1]
            if (s, goal) not in cache:
                cache[s, goal] = distances(adj, goal)
            ds = cache[s, goal]
            q, o = classify(r, path, ds, adj)
            action = [e for e in r["events"] if e["event"] == "thought_action"][-1]
            check(
                action["terminal"] and key in rows and key not in out,
                "terminal identity",
            )
            out[key] = (q, o, ds[q[-1]], action.get("native_stop") == q[-1])
    check(len(out) == 2890 and set(out) == set(rows), "coverage")
    return panel, out


def compare(a, b):
    check(list(a) == list(b), "order")
    count = Counter()
    for k in a:
        qa, oa, _, _ = a[k]
        qb, ob, db, native = b[k]
        kind = (
            "same"
            if qa == qb
            else "shorter"
            if qa[: len(qb)] == qb
            else "longer"
            if qb[: len(qa)] == qa
            else "other"
        )
        lost = oa["success"] - ob["success"]
        count[kind] += 1
        if lost:
            count[kind + ("_lost" if lost > 0 else "_recovered")] += 1
            if lost == 1 and ob["failed_never_near"]:
                count[kind + "_lost_unvisited"] += 1
                if kind == "shorter":
                    count["short_dist_3_to_4"] += int(3 <= db <= 4)
                    count["short_native_last"] += int(native)
    return dict(
        counts=dict(count),
        baseline_queries=sum(len(v[0]) for v in a.values()),
        new_queries=sum(len(v[0]) for v in b.values()),
    )


def report(candidate=None):
    p, a = extract("CW", "anchor", ANCHOR)
    p2, b = extract("GW", "nearstop", FULL)
    check(p == p2, "different panels")
    result = dict(
        script=sha(Path(__file__)),
        control=ANCHOR,
        full=FULL,
        nearstop_vs_anchor=compare(a, b),
    )
    if candidate:
        p3, c = extract("HW", "halfstop", candidate)
        check(p3 == p, "candidate panel")
        result.update(
            candidate=candidate,
            halfstop_vs_anchor=compare(a, c),
            halfstop_vs_nearstop=compare(b, c),
        )
    return result


if __name__ == "__main__":
    print(json.dumps(report(), indent=2, sort_keys=True))
