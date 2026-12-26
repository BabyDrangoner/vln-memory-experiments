"""Aggregate exclusive, synchronized timings. Never use these timings as speed runs."""

from collections import Counter
from read_runs import Run, valid


def breakdown(path):
    r = Run(path)
    valid(r.cfg["mode"] == "phases" and len(r.rows) > 1, "profile expected")
    # Compilation and first allocator use stay in the main timing. Keep them
    # out of the synchronized breakdown so they do not obscure repeated ops.
    rows = r.rows[1:]
    keys = {
        "text": ["text"],
        "other_online": ["features", "panorama", "online", "router"],
        "graph_encoders": ["graph"],
        "targets_loss": ["objectives", "batch_loss", "anchor"],
        "backward": ["backward"],
        "clip_optimizer": ["clip", "adamw"],
        "residual": ["other"],
    }
    parts = Counter()
    for x in rows:
        parts.update(x["phases_ms"])
    valid(set(parts) <= set(sum(keys.values(), [])), "unexpected phase")
    details = {
        k: round(sum(parts[name] for name in labels) / len(rows), 4)
        for k, labels in keys.items()
    }
    valid(
        abs(sum(details.values()) - sum(x["ms"] for x in rows) / len(rows)) < 0.01,
        "phase accounting mismatch",
    )
    return dict(
        run=r.name,
        layout=r.cfg["layout"],
        first=2,
        last=len(r.rows),
        states=sum(x["metrics"]["states"] for x in rows),
        **details,
    )


def unique_shapes(path):
    r = Run(path)
    valid(
        r.cfg["mode"] == "phases" and r.cfg["layout"] == "native",
        "original router required",
    )
    shapes = [tuple(s) for row in r.rows for s in row["shapes"]]
    valid(sum(z[0] for z in shapes) == r.end["states"], "incomplete shapes")
    return dict(
        observations=len(shapes),
        unique=len(set(shapes)),
        axes=["active", "text", "actions", "local"],
        unique_per_axis=[len(set(col)) for col in zip(*shapes, strict=True)],
    )
