"""Independently check the matched 256-update runs and pair full train_dev outcomes."""

import argparse
from collections import Counter
import gzip
import hashlib
import json
import math
from pathlib import Path
import statistics

from pipeline import check, read, sha
from train_arms import ARMS, BASE, FIRST, record

PANEL = (
    "assets",
    "order_sha256",
    "decoder",
    "batch",
    "sources",
    "roster_sha256",
    "by_scan",
)


def checkpoint(root, arm):
    import torch

    folder = root / "runs" / arm
    meta = record(root, arm, FIRST)
    state = torch.load(
        folder / meta["file"], map_location="cpu", weights_only=False, mmap=True
    )
    check(
        state["arm"] == arm and state["config"] == read(folder / "config.json"),
        "config",
    )
    check(state["parent"] == state["initial"] == meta["parent"] == BASE, "parent")
    check(state["step"] == state["scheduler_step"] == FIRST, "step")
    check(state["effect_totals"] == meta["effect_totals"], "unverified counters")
    cfg = dict(state["config"])
    check(cfg.pop("arm") == arm, "wrong intervention")
    signature = {}
    for name in ("router", "encoder"):
        signature[name] = sorted(
            (k, list(t.shape), str(t.dtype)) for k, t in state[name].items()
        )
    check(
        len(signature["router"]) == 81
        and sum(t.numel() for t in state["router"].values()) == 1864129,
        "decision module",
    )
    check(
        sum(t.numel() for t in state["encoder"].values()) == 96978434,
        "fine-tuned encoders",
    )
    stream = [
        (int(i), len(p), hashlib.sha256(p.tobytes()).hexdigest())
        for i, p in state["stream"]
    ]
    check([n for i, n, h in stream] == [11149, 912876], "fit data")
    opt = state["optimizer"]
    steps = {
        g["name"]: sorted({int(opt["state"][k]["step"]) for k in g["params"]})
        for g in opt["param_groups"]
    }
    check(steps["router"] == [40256], "router optimizer")
    staged = arm in ("staged", "combined")
    check(steps["graph"] == ([39904, 39968] if staged else [40000]), "graph optimizer")
    check(steps["language"] == ([39840] if staged else [40000]), "language optimizer")
    z = meta["effect_totals"]
    if arm in ("kd", "combined"):
        check(
            0 < z["kd_accepted"] <= z["teacher_correct"] <= z["states"]
            and z["kd_sum"] > 0,
            "distillation",
        )
    else:
        check("kd_accepted" not in z, "unexpected KD")
    if arm in ("memory", "combined"):
        from tour_train import TourMemory

        memory = TourMemory(state["memory"]["scans"])
        memory.load_state_dict(state["memory"])
        check(memory.clock == FIRST and len(memory.scans) == 49, "memory provenance")
        check(
            z["mem_queries"] == z["states"] and 0 < z["mem_remote"] <= z["mem_hits"],
            "memory hits",
        )
        check(0 < z["mem_corrected"] <= z["mem_policy"], "memory label changes")
    else:
        check(state["memory"] is None and "mem_hits" not in z, "unexpected memory")
    common = dict(config=cfg, signature=signature, streams=stream)
    return common, dict(
        checkpoint_sha256=meta["sha256"],
        optimizer_steps=steps,
        effects=z,
        config_sha256=sha(folder / "config.json"),
    )


def trajectories(folder, digest):
    ident = read(folder / "identity.json")
    key = sha(folder / "identity.json")
    metrics = read(folder / "metrics.json")
    check(
        metrics["identity"] == key and ident["backbone"]["checkpoint_sha256"] == digest,
        "wrong weights",
    )
    check(
        (metrics["split"], metrics["n"], metrics["batch"], metrics["seed"])
        == ("dev", 2890, 4, 627),
        "protocol",
    )
    rows = {}
    for part in sorted(folder.glob("part-*.json.gz")):
        check(
            part.name == f"part-{len(rows):08d}-{sha(part)}.json.gz",
            "incomplete or corrupt chunk",
        )
        chunk = json.loads(gzip.decompress(part.read_bytes()))
        check(chunk["identity"] == key, "chunk identity")
        for r in chunk["rows"]:
            k = (r["scan"], r["index"], r["iid"])
            check(
                k not in rows and r["score"]["sr"] in (0, 1),
                "duplicate or invalid trajectory",
            )
            rows[k] = r["score"]
    check(
        len(rows) == 2890
        and len(ident["by_scan"]) == 12
        and Counter(k[0] for k in rows) == ident["by_scan"],
        "dev panel",
    )
    for metric in ("sr", "spl", "ndtw", "ne", "tl"):
        factor = 100 if metric in ("sr", "spl", "ndtw") else 1
        mean = statistics.mean(v[metric] for v in rows.values()) * factor
        check(math.isclose(mean, metrics[metric], abs_tol=1e-6), "mismatched " + metric)
    return {k: ident[k] for k in PANEL}, rows


def compare(before, after):
    check(list(before) == list(after), "unpaired panel or changed order")
    grouped = {}
    for key in before:
        grouped.setdefault(key[0], []).append(key)

    def diff(keys):
        delta = [after[k]["sr"] - before[k]["sr"] for k in keys]
        return dict(
            n=len(keys),
            recovered=delta.count(1),
            lost=delta.count(-1),
            sr_pp=100 * statistics.mean(delta),
            spl_pp=100
            * statistics.mean(after[k]["spl"] - before[k]["spl"] for k in keys),
        )

    return dict(
        overall=diff(list(before)),
        scenes={s: diff(keys) for s, keys in grouped.items()},
    )


def audit(root, parent):
    scores = read(root / "development.json")
    panel, base = trajectories(parent / "scores/adapt-40000/627/dev", BASE)
    control = None
    result = {}
    for arm in ARMS:
        name = f"{arm}-{FIRST:05d}"
        if name not in scores:
            break
        current, details = checkpoint(root, arm)
        folder = root / "scores" / name / "627/dev"
        protocol, rows = trajectories(folder, details["checkpoint_sha256"])
        check(panel == protocol, "changed development protocol")
        if arm == "control":
            common, control = current, rows
        check(current == common, "config, train_fit stream or model shape differs")
        metrics = read(folder / "metrics.json")
        check(
            scores[name]
            == dict(metrics, arm=arm, step=FIRST, sha256=details["checkpoint_sha256"]),
            "wrong report",
        )
        result[arm] = dict(
            **details,
            **{k: metrics[k] for k in ("sr", "spl", "ndtw", "identity")},
            vs_parent=compare(base, rows)["overall"],
            vs_control=compare(control, rows),
        )
    check(control is not None, "control not ready")
    return dict(
        completed=len(result),
        parent=BASE,
        panel=panel["order_sha256"],
        streams=common["streams"],
        plan=sha(root / "plan.json"),
        audit_sha256=sha(Path(__file__)),
        arms=result,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("parent", type=Path)
    args = p.parse_args()
    print(
        json.dumps(
            audit(args.root, args.parent), indent=2, sort_keys=True, allow_nan=False
        )
    )
