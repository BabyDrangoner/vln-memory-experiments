"""Closed-loop H14 with a persistent panorama bank per IR2R training tour."""
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import networkx as nx
import numpy as np
import torch


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DATA = ROOT / "datasets/R2R"
ROSTER = json.loads((HERE / "roster.json").read_bytes())


def _verified(key):
    data = (DATA / key).read_bytes()
    if sha256(data).hexdigest() != ROSTER["data_sha256"][key]:
        raise ValueError(f"Unexpected R2R file: {key}")
    return data


@lru_cache(1)
def annotations():
    return {str(row["path_id"]): row
            for row in json.loads(_verified("annotations/R2R_train_enc.json"))}


def panel(split, limit=None):
    """Allocate a prefix of each house's original first tour in round-robin order."""
    if split not in ("train_fit", "discovery", "confirm"):
        raise ValueError(f"Unknown training panel: {split}")
    if limit is not None and (not isinstance(limit, int) or limit < 0):
        raise ValueError("Expected non-negative instruction limit")
    tours = json.loads(_verified("tours_iVLN.json"))["train"]
    scans = ROSTER["panels"][split]
    groups = [tours[scan][ROSTER["tour_index"]] for scan in scans]
    left = limit or sum(map(len, groups))
    take = [0] * len(groups)
    for index in range(max(map(len, groups))):
        for i, group in enumerate(groups):
            if left and index < len(group):
                take[i] += 1
                left -= 1
        if not left:
            break
    return [(scan, group[:n]) for scan, group, n in zip(scans, groups, take) if n]


@lru_cache(12)
def _distances(scan):
    from utils.data import load_nav_graphs
    _verified(f"connectivity/{scan}_connectivity.json")
    graph = load_nav_graphs(str(DATA / "connectivity"), [scan])[scan]
    return dict(nx.all_pairs_dijkstra_path_length(graph, weight="weight"))


def _score(rollout, ref):
    # The policy has already committed its terminal viewpoint before scoring.
    path = [v for segment in rollout["paths"] for v in segment]
    assert path[0] == ref[0] and path[-1] == rollout["virtual"][-1][-1]
    distances = _distances(rollout["scan"])
    length = sum(distances[u][v] for u, v in zip(path, path[1:]))
    meters = sum(distances[u][v] for u, v in zip(ref, ref[1:]))
    ne = distances[path[-1]][ref[-1]]
    success = int(ne < 3.0)
    counts = rollout["counts"]
    assert len(path) - 1 == counts.get("physical_edges", 0)
    return dict(success=success, spl=success * meters / max(length, meters, 0.01),
                ne=ne, steps=len(path) - 1, action_steps=len(rollout["paths"]) - 1,
                length=length, endpoint=path[-1], queries=counts["queries"],
                acquisitions=counts.get("real_panorama_acquisitions", 0),
                off_location=counts.get("off_location_queries", 0),
                recalls=sum(e["event"] == "memory_forward" and e["source_iid"] != rollout["iid"]
                            for e in rollout["events"]))


def run_panel(expert, split, limit=None, callback=None):
    """Return physical trajectory scores. callback(iid, scan) runs before each policy."""
    groups = panel(split, limit)
    sys.path[:0] = [p for p in map(str, (ROOT / "Memoir", ROOT / "scale")) if p not in sys.path]
    from nav_src.envs.r2r.iter_env import IR2RNavBatch
    from utils.data import new_simulator
    from planner import Pool, ReadBank, run

    robot, sensor = [new_simulator(str(DATA / "connectivity")) for _ in range(2)]
    original = expert.features
    reader = original if isinstance(original, ReadBank) else ReadBank(original)
    if reader.permitted is not None:
        raise RuntimeError("Outstanding panorama read")
    rows = []
    expert.features = reader
    try:
        for scan, ids in groups:
            pool = Pool(scan, f"{scan}/0")

            def sense(vp, view):
                st = robot.getState()[0]
                assert st.scanId == scan and st.location.viewpointId == vp and st.viewIndex == view
                maker = SimpleNamespace(buffered_state_dict={}, angle_feat_size=4, sim=sensor)
                return IR2RNavBatch.make_candidate(maker, np.zeros((36, 1), np.float32), scan, vp, view)

            for index, iid in enumerate(ids):
                pid, version = iid.split("_")
                row = annotations()[pid]
                assert row["scan"] == scan
                tokens = row["instr_encodings"][int(version)][:200]
                robot.newEpisode([scan], [row["path"][0]], [row["heading"]], [0.0])
                if callback is not None:
                    callback(iid, scan)
                with torch.inference_mode():
                    out = run(expert, 0, robot, pool, reader, sense, iid, tokens)
                assert robot.getState()[0].location.viewpointId == out["paths"][-1][-1]
                rows.append(dict(iid=iid, scan=scan, tour=0, index=index,
                                 **_score(out, row["path"])))
    finally:
        expert.features = original
    return rows
