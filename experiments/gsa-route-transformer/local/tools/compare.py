"""Compare continuous and restarted runs from fresh, dedicated output directories."""

import argparse
import hashlib
import json
from pathlib import Path

import torch


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def load(folder):
    step = sorted(folder.glob("step-*"))[-1]
    state_file = step / "state.pt"
    meta = json.loads((step / "checkpoint.json").read_bytes())
    if digest(state_file) != meta["sha256"]:
        raise ValueError(f"bad checkpoint digest in {step}")
    state = torch.load(state_file, weights_only=True, map_location="cpu")
    if state["identity"] != json.loads((folder / "identity.json").read_bytes()):
        raise ValueError("invalid identity")
    metrics = [
        json.loads(row)
        for file in sorted(folder.glob("metrics-*.jsonl"))
        for row in file.read_text().splitlines()
    ]
    if [row["step"] for row in metrics] != list(range(1, state["step"] + 1)):
        raise ValueError("incomplete or overlapping metric logs")
    elapsed = [row.pop("seconds") for row in metrics]
    return dict(state, metrics=metrics), dict(checkpoint=meta, seconds=elapsed)


def equal(a, b):
    if type(a) is not type(b):
        return False
    if isinstance(a, torch.Tensor):
        return a.dtype == b.dtype and torch.equal(a, b)
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(equal(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(equal(x, y) for x, y in zip(a, b))
    return a == b


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("continuous", type=Path)
    parser.add_argument("restarted", type=Path)
    args = parser.parse_args()
    if args.continuous.samefile(args.restarted):
        parser.error("use independent output directories")
    a, first = load(args.continuous)
    b, second = load(args.restarted)
    if a.keys() != b.keys():
        raise ValueError("checkpoint schema differs")
    match = {k: equal(a[k], b[k]) for k in a}
    delta = max((w - b["router"][k]).abs().max().item() for k, w in a["router"].items())
    print(
        json.dumps(
            dict(
                revision=a["identity"]["revision"],
                device=a["identity"]["device"],
                identity_sha256=digest(args.continuous / "identity.json"),
                matches=match,
                max_router_abs_diff=delta,
                continuous=first,
                restarted=second,
                metrics=a["metrics"],
            ),
            indent=2,
            allow_nan=False,
        )
    )
    if not all(match.values()):
        raise SystemExit("restart mismatch")


if __name__ == "__main__":
    main()
