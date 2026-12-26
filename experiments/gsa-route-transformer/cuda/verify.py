"""Compare two trusted local FarStop runs, including all saved resume state.

The parent and both checksums must be supplied independently of the .pt file.
The WSL saver already reassembled each compact checkpoint with the same
immutable parent. Comparison here needs only its SHA and the changing parts.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch


def sha(file):
    with file.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def require(test, message):
    if not test:
        raise ValueError(message)


def load(path, digest, parent):
    r = json.loads(path.with_suffix(".json").read_bytes())
    run = json.loads((path.parent / "summary.json").read_bytes())
    require(
        path.name == r["file"]
        and path.stat().st_size == r["bytes"]
        and r["config_sha256"] == sha(path.parent / "config.json")
        and sha(path) == digest == r["sha256"] == run["checkpoint_sha256"],
        "checkpoint hash mismatch",
    )
    data = torch.load(path, map_location="cpu", weights_only=False)
    require(
        data["parent"] == parent
        and data["step"] == r["step"]
        and data["config"] == json.loads((path.parent / "config.json").read_bytes()),
        "wrong parent, step or configuration",
    )
    return data


def same(a, b):
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, (tuple, list)):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b, strict=True))
    if isinstance(a, torch.Tensor):
        return a.dtype == b.dtype and torch.equal(a, b)
    if isinstance(a, np.ndarray):
        return a.dtype == b.dtype and np.array_equal(a, b)
    return a == b


def compare(a, b):
    require(a.keys() == b.keys() and a["step"] == b["step"], "unaligned snapshots")
    require(a["router"].keys() == b["router"].keys(), "parameter mismatch")
    w1, w2 = (
        torch.cat([x["router"][k].flatten().double() for k in a["router"]])
        for x in (a, b)
    )
    require(
        bool(torch.isfinite(w1).all() and torch.isfinite(w2).all()),
        "non-finite parameter",
    )
    return dict(
        matched={k: bool(same(a[k], b[k])) for k in a if k != "elapsed"},
        final_step=a["trained_steps"],
        parameters=w1.numel(),
        relative_router_l2=float((w1 - w2).norm() / w1.norm()),
        max_parameter_abs=float((w1 - w2).abs().max()),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("first", type=Path)
    p.add_argument("second", type=Path)
    p.add_argument("--sha256", nargs=2, required=True)
    p.add_argument("--parent", required=True)
    p.add_argument("--exact", action="store_true")
    args = p.parse_args()
    a, b = (
        load(path, digest, args.parent)
        for path, digest in zip((args.first, args.second), args.sha256, strict=True)
    )
    report = compare(a, b)
    report.update(sha256=args.sha256, parent=args.parent)
    print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))
    if args.exact:
        require(all(report["matched"].values()), "restart divergence")
