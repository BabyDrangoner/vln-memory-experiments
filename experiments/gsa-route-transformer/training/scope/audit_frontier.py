"""Confirm which train_fit adjacency sets match the frontier definition in the dev grouping."""

import hashlib
import json
import os
import pickle
from pathlib import Path


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def run():
    x = Path(os.environ["X"])
    fit = json.loads((x / "src/roster.json").read_bytes())["panels"]
    scans = set(fit["train_fit"])
    if len(scans) != 49 or scans & set(fit["confirm"] + fit["discovery"]):
        raise ValueError("fit roster")
    cfg = Path(os.environ["ES"]) / "runs/clean/config.json"
    if sha(cfg) != "4c99b5434596ca435c5b2778a093c18d733f4109483030c916973c5873231eee":
        raise ValueError("control config")
    ids = json.loads(cfg.read_bytes())["base"]["original"]["original"]["train_geometry"]
    rows = {}
    for scan in sorted(scans):
        p = x / "geom" / (scan + ".pkl")
        if sha(p) != ids[scan]:
            raise ValueError("changed training panorama geometry")
        geom = pickle.loads(p.read_bytes())
        q = x / "datasets/R2R/connectivity_full" / (scan + "_connectivity.json")
        raw = json.loads(q.read_bytes())
        graph = {
            v["image_id"]: {
                raw[i]["image_id"]
                for i, edge in enumerate(v["unobstructed"])
                if edge and raw[i]["included"]
            }
            for v in raw
            if v["included"]
        }
        table = {u: {r[0] for r in record[1]} for u, record in geom.items()}
        keys = set(graph) | set(table)
        rows[scan] = dict(
            nodes=len(keys),
            different=sum(graph.get(k) != table.get(k) for k in keys),
            geometry=ids[scan],
            graph=sha(q),
        )
    return dict(
        script=sha(Path(__file__)),
        roster=sha(x / "src/roster.json"),
        nodes=sum(v["nodes"] for v in rows.values()),
        different=sum(v["different"] for v in rows.values()),
        scans=rows,
    )


if __name__ == "__main__":
    print(json.dumps(run(), sort_keys=True, indent=2))
