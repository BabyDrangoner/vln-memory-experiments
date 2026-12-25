"""Read-only counts of annotated moves in the two 49-scene fitting streams."""

from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import pickle
import numpy as np


def check(cond):
    if not cond:
        raise ValueError("unverified train_fit asset or count")


def verified(path, digest):
    with path.open("rb") as f:
        check(hashlib.file_digest(f, "sha256").hexdigest() == digest)
        f.seek(0)
        if path.suffix == ".json":
            return json.load(f)
        return pickle.load(f)


def run():
    root = Path(os.environ["X"])
    fit = root / "fit"
    roster_hash = "9e196f2f993188d4078a51c48580bf4e23d4ef2db88b6cde0ba46510d246ae7d"
    assets_hash = "e3b82e72ad3d6adea3eff3a798348a5c16199a3485aca89d942cc910f55432da"
    panels = verified(root / "src/roster.json", roster_hash)["panels"]
    scans = set(panels["train_fit"])
    check(
        len(scans) == 49
        and not scans.intersection(panels["discovery"] + panels["confirm"])
    )
    assets = verified(fit / "identity.json", assets_hash)
    dist = verified(fit / "distances.pkl", assets["distances.pkl"])
    results = {}
    for name, count in (("train_fit", 11149), ("aug_fit", 912876)):
        paths, ids, offsets, idx = verified(
            fit / (name + ".pkl"), assets[name]["sha256"]
        )
        mult = np.bincount(idx, minlength=len(paths))
        totals = Counter()
        for (scan, path, _), n in zip(paths, mult, strict=True):
            if scan not in scans:
                continue
            moves = path[: min(len(path) - 1, 15)]
            distances = [dist[scan][v][path[-1]] for v in moves]
            near = sum(0 < d < 3 for d in distances)
            n = int(n)
            totals.update(
                path_records=1,
                instructions=n,
                moves=n * len(moves),
                near_moves=n * near,
                instructions_with_near_move=n * int(near > 0),
                paths_with_near_move=int(near > 0),
                exact_goal_before_end=n * sum(d == 0 for d in distances),
            )
        check(totals["instructions"] == count)
        results[name] = dict(totals)
        del paths, ids, offsets, idx
    return dict(
        assets_sha=assets_hash,
        roster_sha=roster_hash,
        fit_scenes=len(scans),
        horizon=15,
        radius_m=3,
        streams=results,
    )


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, sort_keys=True))
