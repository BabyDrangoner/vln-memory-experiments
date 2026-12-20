"""Frozen stage-3 policy, H14 encoders, persistent panorama memory and ordered Table II B4 IR2R evaluation."""
import argparse
from collections import Counter
import gzip
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch

LAB = Path(__file__).resolve().parents[2]
SCALE = PLAN = LAB / "scale"
MEMOIR = LAB / "Memoir"
DATA = LAB / "datasets/R2R"
STAGE = LAB / "selected/stage3.pt"
SELECTION = json.loads((LAB / "selection.json").read_bytes())
CHECKPOINT = SELECTION["checkpoint"]
PANELS = {
    "val_seen": (1011, "b76a57a9d5318eba0d3e23c7ef3d4113791e567f42426393d48cd595654f8d56"),
    "val_unseen": (2349, "c9125d50ace83677c689d4e4687437b16c37b871ab1f35efdc34ea675174b306"),
}


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def save(path, data):
    tmp = path.with_suffix(path.suffix + ".partial")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def identity(args):
    h14 = read(SCALE / "config-h14-alone.json")
    files = [Path(__file__), LAB / "lab/terminal.py", PLAN / "planner.py", SCALE / "expert.py", SCALE / "online.py",
             MEMOIR / "nav_src/envs/r2r/iter_env.py", MEMOIR / "nav_src/envs/r2r/data_utils.py",
             MEMOIR / "nav_src/envs/eval_utils.py", MEMOIR / "utils/data.py",
             *(LAB / "src" / n for n in ("model.py","collector.py","evaluate.py","env.py","roster.json"))]
    code = {p.relative_to(LAB).as_posix():sha(p) for p in files}
    weights = dict(h14=h14["external_assets"][h14["paths"]["checkpoint"]], route=sha(STAGE))
    assert weights["route"]==CHECKPOINT
    cfg = dict(batch=4, seed=args.seed, arm="routeformer_sap5", controller="all-action-stage3-retrained",stage=3,
               epoch=SELECTION["epoch"],decoder=SELECTION["decoder"],recipe=SELECTION["selected"],
               native_config_sha256=sha(SCALE / "config-h14-alone.json"), weights=weights,
               max_action_len=15,robots=1,instruction_reset=False,old_heads=False,
               training_manifest_sha256=sha(LAB/"selected/manifest.json"))
    return dict(config=cfg, config_sha256=digest(cfg), code_sha256=digest(code),
                checkpoint_sha256=digest(weights), code_files=code)


class EnvObserverFeatures:
    """Scheduling-only observations. Every learned visual input is read by the H14 photo bank."""
    blank = np.zeros((36, 1), np.float32)

    def get_image_feature(self, scan, vp):
        return self.blank


def make_env(args):
    sys.path.insert(0, str(MEMOIR))
    from nav_src.envs.r2r.iter_env import IR2RNavBatch
    from nav_src.envs.r2r.data_utils import construct_instrs
    split = args.panel
    count, expected_ids = PANELS[split]
    tours = read(DATA / "tours_iVLN.json")[split]
    ids = [iid for groups in tours.values() for group in groups for iid in group]
    assert len(set(ids)) == len(ids) == count
    assert digest(sorted(ids)) == expected_ids
    ids = set(ids)
    members = [r for r in construct_instrs(str(DATA / "annotations"), "r2r", [split], "bert", 200)
               if r["instr_id"] in ids]
    env = IR2RNavBatch(EnvObserverFeatures(), members, str(DATA / "connectivity"), tours, 1,
                       batch_size=args.batch, angle_feat_size=4, seed=args.seed, name=split)
    assert set(env.gt_trajs) == ids
    asset_keys = ["tours_iVLN.json", f"annotations/R2R_{split}_enc.json",
                  *[f"connectivity/{scan}_connectivity.json" for scan in sorted(tours)]]
    assets = {k: sha(DATA / k) for k in asset_keys}
    return env, ids, tours, assets


def evaluate(a):
    out = a.output.resolve()
    ident = identity(a)
    if a.identity_only:
        print(json.dumps(ident))
        return
    split = a.panel
    plan = read(LAB/"access"/out.name/"plan.json")
    assert ident == plan["identity"] and a.seed==ident["config"]["seed"] and a.batch==4
    assert out.name == plan["runs"][split]["access_id"]
    assert plan["runs"][split]["count"] == PANELS[split][0]
    if split == "val_unseen":
        rec = read(a.receipt)
        req = rec["request"]
        assert rec["event"] == "registered" and rec["access_id"] == out.name and rec["registered_utc"]
        assert all(ident[k] == req[k] for k in ("code_sha256", "config_sha256", "checkpoint_sha256"))
        assert req["seed"] == a.seed and req["split"] == split and not req["subset"] and req["expected_episodes"] == 2349
        ident["registration_sha256"] = sha(a.receipt)
    out.mkdir(parents=True, exist_ok=False)
    assert torch.cuda.is_available()
    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    torch.cuda.manual_seed_all(a.seed)
    torch.set_num_threads(1)
    sys.path[:0] = [str(PLAN), str(SCALE)]
    from expert import Expert
    from planner import Pool, ReadBank
    from terminal import run

    from evaluate import intercept
    from model import Router
    expert = Expert("cuda", SCALE / "config-h14-alone.json")
    expert.model.requires_grad_(False)
    net = Router()
    state = torch.load(STAGE, map_location="cpu", weights_only=False)
    assert (state["stage"],state["epoch"]) == (3,SELECTION["epoch"]) and state["config"]==read(LAB/"selected/manifest.json")
    assert state["config"]["source"]["model.py"]==ident["code_files"]["src/model.py"]
    net.load_state_dict(state["model"], strict=True)
    del state,net.g_read,net.l_read
    net.eval().requires_grad_(False).to("cuda")
    assert sum(p.numel() for p in net.parameters())==1864129
    env, ids, tours, assets = make_env(a)
    reader = ReadBank(expert.features)
    expert.features = reader
    ident.update(split=split, panel=a.panel, seed=a.seed, assets=assets, tours=tours,
                 gpu=torch.cuda.get_device_name(), h14=expert.identity)
    save(out / "identity.json", ident)
    results = {}
    positions = {}
    pools = {}
    epochs = Counter()
    observed_counts = Counter()
    batches = 0
    start = time.monotonic()
    with intercept(expert.model,net,3) as ctr, gzip.open(out / "physical-timeline.jsonl.gz", "xt", compresslevel=2) as trace, torch.inference_mode():
        while len(results) < len(ids):
            obs, _ = env.reset()
            batches += 1
            for i, cluster in enumerate(obs):
                current = cluster[0]
                if current is None:
                    continue
                iid, scan = current["instr_id"], current["scan"]
                index = int(env.tour_batch_probe[i, 0])
                tour = env.tour_batch[i][0]
                assert tour[index] == iid and tour in tours[scan]
                if index == 0:
                    epochs[i] += 1
                    positions[i] = (scan, tuple(tour), -1)
                assert positions[i] == (scan, tuple(tour), index - 1)
                positions[i] = (scan, tuple(tour), index)
                if iid in results:
                    # The loader wraps entire tours for padding; never rerun already scored IDs.
                    continue
                if index == 0:
                    owner = f"{i}/0/{epochs[i]}"
                    pools[i] = Pool(scan, owner)
                pool = pools[i]
                assert pool.scan == scan
                sim = env.env.sims[i][0]
                tokens = current["instr_encoding"]
                def sense(node, view):
                    s = sim.getState()[0]
                    assert s.scanId == scan and s.location.viewpointId == node
                    maker = SimpleNamespace(buffered_state_dict={}, angle_feat_size=4, sim=env.sim)
                    return type(env).make_candidate(maker, EnvObserverFeatures.blank, scan, node, view)
                r = run(expert, (i, 0), sim, pool, reader, sense, iid, tokens, decoder=ident["config"]["decoder"])
                assert sim.getState()[0].location.viewpointId == r["paths"][-1][-1]
                trace.write(json.dumps(r, separators=(",", ":"), allow_nan=False) + "\n")
                observed_counts.update(r["counts"])
                row = dict(instr_id=iid, scan=scan, trajectory=r["paths"], gt_path=current["gt_path"],
                           gt_length=current["distance"])
                for key in ("imagined_obs", "obs_labels", "obs_soft_labels", "imagined_actions", "action_labels"):
                    row[key] = [[] for _ in range(5)]
                results[iid] = row
            env.check_reach()
            trace.flush()
            if batches % 5 == 0:
                print(f"batch {batches}: {len(results)}/{len(ids)}", flush=True)
    assert ctr["route_calls"] == observed_counts["queries"] and not any(ctr["head_calls"].values())
    expert.close()
    assert set(results) == ids
    ordered = [results[i] for i in sorted(ids)]
    metrics, detail = env.eval_metrics(ordered)
    metrics = {key: float(v) for key, v in metrics.items() if not isinstance(v, list)}
    save(out / "metrics.json", metrics)
    save(out / "predictions.json", [{k:r[k] for k in ("instr_id","scan","trajectory","gt_path")} for r in ordered])
    keys = ("instr_id", "scan", "success", "oracle_success", "spl", "nav_error", "oracle_error",
            "trajectory_lengths", "trajectory_steps", "action_steps", "nDTW", "SDTW", "CLS")
    episodes = [dict(zip(keys, row)) for row in zip(*(detail[k] for k in keys), strict=True)]
    with (out / "episodes.jsonl").open("x") as dst:
        for row in episodes:
            dst.write(json.dumps(row, allow_nan=False) + "\n")
    elapsed = time.monotonic() - start
    done = dict(split=split, batch_size=a.batch, seed=a.seed, replicas=1, panel=a.panel, arm="routeformer_sap5",
                expected_instructions=len(ids), completed_instructions=len(ordered), member_ids_sha256=digest(sorted(ids)),
                composite_checkpoint_sha256=ident["checkpoint_sha256"], assets=assets, counts=observed_counts,
                head_counts={}, route_calls=ctr["route_calls"], old_head_calls=ctr["head_calls"], elapsed_seconds=elapsed,
                peak_reserved_mib=torch.cuda.max_memory_reserved() / 2**20)
    save(out / "complete.json", done)
    print(json.dumps({"instructions": len(ordered), "time": elapsed, "metrics": metrics}), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--panel", choices=PANELS, required=True)
    p.add_argument("--batch", type=int, choices=(4,), required=True)
    p.add_argument("--seed", type=int, choices=(0,1,2), required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--receipt", type=Path)
    p.add_argument("--identity-only", action="store_true")
    args = p.parse_args()
    if not __debug__:
        p.error("the evaluator requires enabled assertions")
    if args.panel == "val_unseen" and not args.identity_only and not args.receipt:
        p.error("val_unseen requires a frozen ledger registration")
    evaluate(args)
