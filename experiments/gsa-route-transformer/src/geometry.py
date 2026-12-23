"""Build static MatterSim adjacency for the GSA sensor, without image features.

Only expose a cached row when the robot actually acquires that viewpoint.
No labels, shortest paths, image features, or policy state are read here.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import pickle
import sys
import time
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CONN = ROOT / "datasets/R2R/connectivity_full"
OUT = ROOT / "geom"


def sweep(sim, scan, vp):
    """Match GSAR2RNavBatch.make_candidate's first-seen order and strict tie rule."""
    best = {}
    for ix in range(36):
        if ix == 0:
            sim.newEpisode([scan], [vp], [0.0], [math.radians(-30)])
        else:
            sim.makeAction([0], [1.0], [1.0 if ix % 12 == 0 else 0.0])
        s = sim.getState()[0]
        if s.viewIndex != ix or s.scanId != scan or s.location.viewpointId != vp:
            raise RuntimeError(("unexpected MatterSim state", scan, vp, ix))
        for loc in s.navigableLocations[1:]:
            d = np.sqrt(loc.rel_heading ** 2 + loc.rel_elevation ** 2)
            other = loc.viewpointId
            if other not in best or d < best[other][0]:
                best[other] = (d, (other, ix, (loc.x, loc.y, loc.z),
                                  float(s.heading + loc.rel_heading),
                                  float(s.elevation + loc.rel_elevation)))
    pos = (s.location.x, s.location.y, s.location.z)
    return pos, [item for _, item in best.values()]


def reference(sim, sensor, scan, vp):
    """Check the official unmodified candidate sweep and actual Pool conversion."""
    from gsa_env import GSAR2RNavBatch
    from planner import Pool
    sim.newEpisode([scan], [vp], [math.radians(120)], [math.radians(30)])
    state = SimpleNamespace(buffered_state_dict={}, angle_feat_size=4, sim=sensor)
    blank = np.zeros((36, 1), np.float32)

    def sense(node, view):
        return GSAR2RNavBatch.make_candidate(state, blank, scan, node, view)

    pool = Pool(scan, "geometry-check")
    pool.acquire(sim, SimpleNamespace(acquire=lambda *_: None), sense, "geometry", 0, [])
    row = pool.photos[vp]
    return row["position"], row["adjacent"]


def atomic(path, data):
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("wb") as fp:
        fp.write(data)
        fp.flush()
        os.fsync(fp.fileno())
    tmp.replace(path)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def order():
    panels = json.loads(Path(__file__).with_name("roster.json").read_bytes())["panels"]
    priority = list(dict.fromkeys(panels["train_fit"] + panels["discovery"] + panels["confirm"]))
    scans = (CONN / "scans.txt").read_text().split()
    if len(priority) != 61 or not set(priority) <= set(scans):
        raise ValueError(("missing MP3D training scans", sorted(set(priority) - set(scans))))
    if len(set(scans)) != len(scans) or any(Path(s).name != s for s in scans):
        raise ValueError("Invalid scans.txt")
    return priority + [s for s in scans if s not in priority]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-all", action="store_true",
                        help="Compare every row to Pool.acquire instead of one per scene.")
    args = parser.parse_args()
    sys.path[:0] = [str(ROOT / "Memoir"), str(ROOT / "scale")]
    import MatterSim
    import gsa_env
    import planner
    from utils import data
    scans = order()
    OUT.mkdir(exist_ok=True)
    simulator, sensor = [data.new_simulator(str(CONN)) for _ in range(2)]
    sources = {name: sha(Path(path).read_bytes()) for name, path in (
        ("geometry", __file__), ("MatterSim", MatterSim.__file__), ("gsa_env", gsa_env.__file__),
        ("planner", planner.__file__), ("utils.data", data.__file__))}
    started = time.monotonic()
    receipts = {}
    n_rows = n_edges = n_checks = 0
    print("Geometry sweep", len(scans), "scans, first 61 MP3D train", flush=True)
    for i, scan in enumerate(scans, 1):
        raw = (CONN / (scan + "_connectivity.json")).read_bytes()
        points = [r["image_id"] for r in json.loads(raw) if r["included"]]
        if not points or len(set(points)) != len(points):
            raise ValueError(("invalid graph", scan))
        dst, tag = OUT / (scan + ".pkl"), OUT / (scan + ".meta.json")
        stamp = dict(scan=scan, connectivity_sha256=sha(raw), sources=sources)
        if dst.exists() and tag.exists():
            receipt = json.loads(tag.read_bytes())
            blob = dst.read_bytes()
            if receipt["identity"] != stamp or receipt["sha256"] != sha(blob):
                raise ValueError(("stale or corrupt geometry", scan))
            cache = pickle.loads(blob)
        else:
            cache = {vp: sweep(simulator, scan, vp) for vp in points}
            blob = pickle.dumps(cache, protocol=5)
        if list(cache) != points:
            raise ValueError(("viewpoint mismatch", scan))
        for vp, (pos, edges) in cache.items():
            if not all(math.isfinite(x) for x in pos):
                raise ValueError(("nonfinite position", scan, vp))
            for v, ix, p, h, e in edges:
                if (v == vp or v not in cache or cache[v][0] != p or not 0 <= ix < 36 or
                        not math.isfinite(h) or not math.isfinite(e)):
                    raise ValueError(("invalid edge", scan, vp, v))
        checks = points if args.verify_all else [points[len(points)//2]]
        for vp in checks:
            if cache[vp] != reference(simulator, sensor, scan, vp):
                raise ValueError(("Pool.acquire mismatch", scan, vp))
        n_checks += len(checks)
        n_rows += len(cache)
        edge_count = sum(len(edges) for _, edges in cache.values())
        n_edges += edge_count
        receipt = dict(identity=stamp, sha256=sha(blob), viewpoints=len(points), edges=edge_count,
                       verified=len(checks))
        if not (dst.exists() and tag.exists()):
            atomic(dst, blob)
            atomic(tag, json.dumps(receipt, sort_keys=True).encode())
        receipts[scan] = receipt["sha256"]
        progress = dict(done=i, total=len(scans), last=scan, train_ready=i >= 61, viewpoints=n_rows,
                        edges=n_edges, verified=n_checks, seconds=round(time.monotonic()-started, 2))
        atomic(OUT/"progress.json", json.dumps(progress).encode())
        if i == 61 or i == len(scans):
            name = "train-ready.json" if i == 61 else "complete.json"
            atomic(OUT/name, json.dumps(dict(**progress, hashes=receipts), indent=2).encode())
        if i <= 3 or i % 10 == 0 or i in (61, len(scans)):
            print(json.dumps(progress), flush=True)


if __name__ == "__main__":
    main()
