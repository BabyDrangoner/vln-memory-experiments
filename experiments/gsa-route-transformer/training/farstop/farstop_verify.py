"""CPU-only integrity check for the staged train_fit states. Does not call a navigation policy."""

import argparse
import os
from farstop_storage import state_dir
from halfstop_diagnostics import check_totals
from pathlib import Path
import json
import torch
from farstop_plan import ARMS, SEGMENTS, record, validate
from arrival_state import unpack
from pipeline import check, read, sha


def audit(root, parent, fork):
    validate(root, fork, parent)
    streams = {}
    result = {}
    for arm in ARMS:
        folder = state_dir(root) / "runs" / arm
        for k in SEGMENTS:
            if not (folder / f"step-{k:05d}.json").is_file():
                continue
            rec = record(root, arm, k)
            ck = unpack(fork, folder / rec["file"], rec["sha256"])
            cfg = read(folder / "config.json")
            check(
                ck["config"] == cfg
                and cfg["names"] == ck["names"]
                and cfg["plan"] == sha(root / "plan.json"),
                "experiment",
            )
            check(
                ck["arm"] == arm
                and ck["step"] == k
                and ck["effect_totals"] == rec["effect_totals"],
                "record",
            )
            actual = {
                g["name"]: sorted(
                    {int(ck["optimizer"]["state"][i]["step"]) for i in g["params"]}
                )
                for g in ck["optimizer"]["param_groups"]
            }
            check(
                actual
                == dict(router=[41856 + k], graph=[41504, 41568], language=[41440]),
                "unexpected Adam steps",
            )
            check(
                sum(t.numel() for t in ck["encoder"].values()) == 96978434
                and sum(t.numel() for t in ck["router"].values()) == 1864129
                and ck["counts"] == dict(router=1864129, language=0, graph=0),
                "model",
            )
            import hashlib

            summary = [
                [int(i), len(p), hashlib.sha256(p.tobytes()).hexdigest()]
                for i, p in ck["stream"]
            ]
            check(streams.setdefault(k, summary) == summary, "sample order")
            matched = read(Path(os.environ["HW"]) / "verified-states.json")["results"][
                f"halfstop-{k:05d}"
            ]
            check(summary == matched["stream"], "control order")
            check(
                cfg["teacher"] == ck["parent"]
                and ck["effect_totals"]["anchor_kl_sum"] > 0
                and check_totals(ck["effect_totals"])
                and cfg["hard_far_weight"] == 0.25 and cfg["hard_far_max_t"] == 13
                and 0 < ck["effect_totals"]["hard_far_episodes"] <= k*8
                and 0 <= ck["effect_totals"]["hard_far_high"] <= ck["effect_totals"]["hard_far_episodes"]
                and 0 < ck["effect_totals"]["hard_far_loss_sum"] < float("inf"),
                "distillation",
            )
            check(
                ck["effect_totals"]["examples"] == k * 8
                and len(ck["memory"]["scans"]) == 49,
                "training data",
            )
            result[f"{arm}-{k:05d}"] = dict(
                record=rec,
                optimizer=actual,
                memory=ck["memory"]["sha256"],
                stream=summary,
            )
            del ck
    return dict(
        results=result,
        script=sha(Path(__file__)),
        plan=sha(root / "plan.json"),
        revision=(root / "revision.txt").read_text().strip(),
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    p = argparse.ArgumentParser()
    for k in ("root", "parent", "fork"):
        p.add_argument(k, type=Path)
    args = p.parse_args()
    print(
        json.dumps(audit(args.root, args.parent, args.fork), indent=2, sort_keys=True)
    )
