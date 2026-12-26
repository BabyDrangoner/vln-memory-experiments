"""Training-only geometry for GSA-R2R on hosts without MatterSim.

Use the candidate cache's 36-view indices and bearings. Verify every included
edge and bearing against the pinned train_fit connectivity. This adapter does
not read simulator pickles or implement the evaluation environment.
"""

import hashlib
import json
import math
from pathlib import Path
import struct

import networkx as nx


ROOT = Path(__file__).resolve().parents[3]
FIT_MANIFEST = (
    ROOT / "results/20261225-gsa-training/dev/scope/fit-geometry-verified.json"
)
FIT_SHA256 = "084e2df97e4d35fb72dfe83a0145b6e0245f1eccfd8431885d685f3a731df07c"
CANDIDATES_SHA256 = "cead28ce0d9b248766c5295338e0809eeedfec499b1eafd39e15e63609394d14"
STEP = math.pi / 6


def _verified_json(path, expected):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError(f"SHA-256 mismatch for {path}")
    return json.loads(raw)


def _bearing(source, target, row):
    view, _, rel_h, rel_e = row
    dx, dy, dz = (b - a for a, b in zip(source, target))
    h = math.atan2(dx, dy)
    e = math.atan2(dz, math.hypot(dx, dy))
    nearest = round(h / STEP) % 12 + 12 * (1 + min(1, max(-1, round(e / STEP))))
    heading = (view % 12) * STEP + rel_h
    elevation = (view // 12 - 1) * STEP + rel_e
    if not (
        type(view) is int
        and view == nearest
        and abs(math.remainder(heading - h, math.tau)) < 1e-6
        and abs(elevation - e) < 1e-6
    ):
        raise ValueError(f"inconsistent candidate projection {row}")
    return view, heading, elevation


def _sweep_order(edge):
    # geometry.sweep inserts a neighbor when first visible, then updates its
    # best view in place. MatterSim's horizontal FOV is 60° * 640/480. All
    # neighbors first enter in the -30° ring, sorted by angular distance.
    _, _, _, heading, elevation = edge
    for i in range(12):
        relative = math.remainder(heading - i * STEP, math.tau)
        if abs(relative) <= math.radians(40):
            return i, math.hypot(relative, elevation + STEP)
    raise ValueError("candidate outside panorama")


def _scene(scan, rows, cache):
    # Keep full JSON precision for teacher distances (load_nav_graphs), but use
    # MatterSim's float32 camera coordinates for bearings and acquired memory.
    xyz = {
        row["image_id"]: tuple(row["pose"][k] for k in (3, 7, 11))
        for row in rows
        if row["included"]
    }
    positions = {
        vp: struct.unpack("3f", struct.pack("3f", *p)) for vp, p in xyz.items()
    }
    graph = nx.Graph()
    for i, row in enumerate(rows):
        if not row["included"]:
            continue
        src = row["image_id"]
        for j, edge in enumerate(row["unobstructed"]):
            if edge and rows[j]["included"]:
                dst = rows[j]["image_id"]
                if not rows[j]["unobstructed"][i]:
                    raise ValueError(f"asymmetric edge {scan}/{src}/{dst}")
                dx, dy, dz = (a - b for a, b in zip(xyz[src], xyz[dst]))
                graph.add_edge(src, dst, weight=(dx**2 + dy**2 + dz**2) ** 0.5)
    if not nx.is_connected(graph):
        raise ValueError(f"disconnected training graph {scan}")

    scene = {}
    # The sweep includes six isolated cameras across train_fit. Preserve them
    # in geometry, but match load_nav_graphs by keeping them out of Dijkstra.
    for src in positions:
        neighbors = cache.get(f"{scan}_{src}")
        if neighbors is None or set(neighbors) != set(graph.adj.get(src, ())):
            raise ValueError(f"inconsistent candidate set {scan}/{src}")
        adjacent = []
        for dst, row in neighbors.items():
            view, h, e = _bearing(positions[src], positions[dst], row)
            adjacent.append((dst, view, positions[dst], h, e))
        adjacent.sort(key=_sweep_order)
        scene[src] = positions[src], adjacent
    return scene, dict(nx.all_pairs_dijkstra_path_length(graph))


def load_geometry(
    connectivity_dir: Path, scans: set[str], *, candidates: Path | None = None
):
    """Return batch.State geometry and teacher distances for a train_fit subset."""
    allowed = _verified_json(FIT_MANIFEST, FIT_SHA256)["scans"]
    if not scans or not scans.issubset(allowed):
        raise ValueError("geometry requires a nonempty subset of train_fit")
    if candidates is None:
        candidates = (
            connectivity_dir.parent / "annotations/scanvp_candview_relangles.json"
        )
    cache = _verified_json(candidates, CANDIDATES_SHA256)
    geom, dist = {}, {}
    for scan in sorted(scans):
        path = connectivity_dir / f"{scan}_connectivity.json"
        rows = _verified_json(path, allowed[scan]["graph"])
        geom[scan], dist[scan] = _scene(scan, rows, cache)
        if len(geom[scan]) != allowed[scan]["nodes"]:
            raise ValueError(f"unexpected training node count {scan}")
    return geom, dist
