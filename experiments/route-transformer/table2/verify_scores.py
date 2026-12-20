"""Independent, read-only IR2R scoring of a completed batch-4 evaluation.

Every trajectory segment contributes all its physical viewpoints. The tour DTW
uses the same constrained reference columns as Memoir's symmetric1 scorer.
"""
from functools import lru_cache
import hashlib
import heapq
import json
import math
from pathlib import Path


# Instructions, scenes, tours, and the SHA-256 of the sorted instruction roster.
PANELS = {
    "val_seen": (1011, 53, 159, "b76a57a9d5318eba0d3e23c7ef3d4113791e567f42426393d48cd595654f8d56"),
    "val_unseen": (2349, 11, 33, "c9125d50ace83677c689d4e4687437b16c37b871ab1f35efdc34ea675174b306"),
}
METRICS = {
    "sr": "success", "oracle_sr": "oracle_success", "spl": "spl",
    "nDTW": "nDTW", "SDTW": "SDTW", "CLS": "CLS",
    "action_steps": "action_steps", "steps": "trajectory_steps",
    "lengths": "trajectory_lengths", "nav_error": "nav_error", "oracle_error": "oracle_error",
}
PERCENT = {"sr", "oracle_sr", "spl", "nDTW", "SDTW", "CLS"}


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _match(actual, recorded, key):
    _require(math.isfinite(actual) and math.isclose(actual, recorded, rel_tol=1e-8, abs_tol=1e-6),
             f"{key}: computed {actual}, recorded {recorded}")


def _read(path):
    return json.loads(path.read_bytes())


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _geometry(nodes):
    """Build a graph from the MP3D pose translations. Cache paths for one scene."""
    graph = {node["image_id"]: {} for node in nodes if node["included"]}
    for i, u in enumerate(nodes):
        if not u["included"]:
            continue
        for j in range(i):
            v = nodes[j]
            if not v["included"]:
                continue
            _require(u["unobstructed"][j] == v["unobstructed"][i], "Asymmetric edge")
            if u["unobstructed"][j]:
                a, b = u["image_id"], v["image_id"]
                length = math.sqrt(sum((u["pose"][k] - v["pose"][k]) ** 2 for k in (3, 7, 11)))
                graph[a][b] = graph[b][a] = length

    @lru_cache(maxsize=None)
    def shortest(start):
        best = {start: 0.}
        queue = [(0., start)]
        while queue:
            cost, src = heapq.heappop(queue)
            if best[src] != cost:
                continue
            for dst, edge in graph[src].items():
                if cost + edge < best.get(dst, math.inf):
                    best[dst] = cost + edge
                    heapq.heappush(queue, (cost + edge, dst))
        return best

    return graph, shortest


def _ndtw(query, reference, shortest, anchors=None):
    """Min-cost DTW with up, left, diagonal steps. anchors[reference] pins the query index."""
    anchors = anchors or {}
    previous = [0.] + [math.inf] * len(reference)
    for i, vp in enumerate(query):
        dist = shortest(vp)
        row = [math.inf] * (len(reference) + 1)
        for j, ref in enumerate(reference):
            if anchors.get(j, i) == i or (i == 0 and j == 0):
                row[j + 1] = dist[ref] + min(previous[j + 1], row[j], previous[j])
        previous = row
    # If the reference has no free alignment column, an impossible alignment
    # has infinite cost and therefore contributes zero, as in the prior audits.
    return math.exp(-previous[-1] / (3 * len(reference)))


def _tour(paths, references, shortest):
    query, gold, anchors = [], [], {}
    for path, ref in zip(paths, references, strict=True):
        if query:
            # Both the end of one instruction and start of the next are fixed.
            anchors[len(gold) - 1] = len(query) - 1
            anchors[len(gold)] = len(query)
        query.extend(path)
        gold.extend(ref)
    return 100 * _ndtw(query, gold, shortest, anchors)


def _episode(segments, ref, graph, shortest):
    _require(segments and all(isinstance(s, list) and s for s in segments), "Invalid movement segment")
    path = [vp for segment in segments for vp in segment]
    _require(path[0] == ref[0] and len(segments[0]) == 1, "Invalid start")

    def length(nodes):
        for u, v in zip(nodes, nodes[1:]):
            _require(u == v or v in graph[u], f"Missing physical edge {u} to {v}")
        return math.fsum(shortest(u)[v] for u, v in zip(nodes, nodes[1:]))

    length_pred, length_ref = length(path), length(ref)
    ne = shortest(path[-1])[ref[-1]]
    oracle = min(shortest(vp)[ref[-1]] for vp in path)
    success = int(ne < 3.)
    ndtw = _ndtw(path, ref, shortest)
    coverage = math.fsum(math.exp(-min(shortest(u)[v] for v in path) / 3) for u in ref) / len(ref)
    expected = coverage * length_ref
    scores = dict(success=success, oracle_success=int(oracle < 3.),
                  spl=success * length_ref / max(length_ref, length_pred, .01),
                  nDTW=ndtw, SDTW=success * ndtw,
                  CLS=coverage * expected / (expected + abs(expected - length_pred)),
                  action_steps=len(segments) - 1, trajectory_steps=len(path) - 1,
                  trajectory_lengths=length_pred, nav_error=ne, oracle_error=oracle)
    return path, scores


def verify(folder, split, data, seed):
    """Rescore one completed split against local annotations and connectivity, without writes."""
    folder, data = Path(folder), Path(data)
    n, houses, tour_count, roster_sha = PANELS[split]
    ident = _read(folder / "identity.json")
    tours = _read(data / "tours_iVLN.json")[split]
    _require(ident["split"] == split and ident["tours"] == tours, "Split or tour order mismatch")
    roster = [iid for groups in tours.values() for group in groups for iid in group]
    _require(len(tours) == houses and sum(map(len, tours.values())) == tour_count, "Wrong scene/tour count")
    _require(len(set(roster)) == len(roster) == n and _digest(sorted(roster)) == roster_sha,
             "Incomplete or altered instruction roster")
    annotation = f"annotations/R2R_{split}_enc.json"
    keys = ["tours_iVLN.json", annotation, *[f"connectivity/{s}_connectivity.json" for s in tours]]
    assets = {k: _sha(data / k) for k in keys}
    _require(assets == ident["assets"], "Evaluation assets differ from local scoring assets")
    done = _read(folder / "complete.json")
    _require(done["split"] == split and done["batch_size"] == 4 and done["seed"] == seed and seed in (0,1,2), "Run mismatch")
    _require(done["completed_instructions"] == done["expected_instructions"] == n, "Incomplete split")
    _require(done["assets"] == assets and done["member_ids_sha256"] == roster_sha, "Completion mismatch")
    annotations = {str(a["path_id"]): a for a in _read(data / annotation)}
    preds = _read(folder / "predictions.json")
    rows = [json.loads(line) for line in (folder / "episodes.jsonl").read_bytes().splitlines()]
    predictions = {p["instr_id"]: p for p in preds}
    episodes = {e["instr_id"]: e for e in rows}
    _require(len(rows) == len(preds) == n and predictions.keys() == episodes.keys() == set(roster),
             "Duplicate, missing or unexpected prediction IDs")

    scores, tour_rows = [], []
    for scan, groups in tours.items():
        graph, shortest = _geometry(_read(data / f"connectivity/{scan}_connectivity.json"))
        for index, ids in enumerate(groups):
            paths, references = [], []
            for iid in ids:
                pred, saved = predictions[iid], episodes[iid]
                pid, version = iid.split("_")
                gold = annotations[pid]
                _require(pred["scan"] == saved["scan"] == gold["scan"] == scan, f"{iid}: scan mismatch")
                _require(0 <= int(version) < len(gold["instructions"]), f"{iid}: unknown instruction")
                _require(pred["gt_path"] == gold["path"], f"{iid}: reference path mismatch")
                path, score = _episode(pred["trajectory"], gold["path"], graph, shortest)
                for key, value in score.items():
                    _match(value, saved[key], f"{iid}/{key}")
                scores.append(score)
                paths.append(path)
                references.append(gold["path"])
            tour_rows.append(dict(scan=scan, index=index, n=len(ids), t_nDTW=_tour(paths, references, shortest)))

    original = _read(folder / "metrics.json")
    metrics = {}
    for metric, key in METRICS.items():
        scale = 100 if metric in PERCENT else 1
        metrics[metric] = scale * math.fsum(r[key] for r in scores) / n
        _match(metrics[metric], original[metric], metric)
    metrics["t_ndtw"] = math.fsum(t["n"] * t["t_nDTW"] for t in tour_rows) / n
    if "t_ndtw" in original:
        _match(metrics["t_ndtw"], original["t_ndtw"], "t_ndtw")
    return dict(split=split, n=n, successes=sum(row["success"] for row in scores),
                metrics=metrics, houses=houses, tour_count=tour_count, tours=tour_rows,
                member_ids_sha256=roster_sha, tour_scores_sha256=_digest(tour_rows),
                tour_weight="instruction_count", trajectory="all physical viewpoints")
