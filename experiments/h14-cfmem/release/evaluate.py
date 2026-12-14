"""Frozen H14 candidate runner; environment construction follows the Table II evaluator."""
import argparse
from collections import Counter
import gzip
import importlib.util
import json
import os
from pathlib import Path
import random
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch


def load_file(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


HERE = Path(__file__).resolve().parent
BASE = HERE / "table2_evaluate.py"
if not BASE.exists():
    BASE = HERE.parent / "h14_memory_table2/evaluate.py"
base = load_file("table2_driver", BASE)
PLAN, SCALE = base.PLAN, base.SCALE
read, sha, make_env, save, digest = base.read, base.sha, base.make_env, base.save, base.digest
EnvObserverFeatures = base.EnvObserverFeatures


def identity(args):
    ident = base.identity(args)
    root = args.bundle.resolve()
    config = read(root / "config.json")
    files = {}
    assets = {}
    for path in sorted(root.rglob("*")):
        if "__pycache__" in path.parts or path.suffix == ".pyc":
            continue
        if path.is_symlink():
            raise ValueError(f"Freeze the file itself instead of a symlink: {path}")
        if path.is_file():
            target = files if path.suffix == ".py" else assets
            target[path.relative_to(root).as_posix()] = sha(path)
    assert "policy.py" in files and "config.json" in assets
    ident["code_files"]["execution_evaluate.py"] = sha(Path(__file__))
    ident["code_files"].update({"bundle/" + k: v for k, v in files.items()})
    # The simulator kit installs its own Memoir module. Bind the actual backend as
    # well as the original checkpoint and source files used in training.
    sys.path[:0]=[str(root), str(base.MEMOIR)]
    import world
    import vlnbert.vilmodel, vlnbert.drama_mamba2, utils.transformer_decoder, utils.ops
    fixed=world.identity()
    assert config["crossmem"]["assets"]==fixed
    for mod in (vlnbert.vilmodel,vlnbert.drama_mamba2,utils.transformer_decoder,utils.ops):
        p=Path(mod.__file__)
        key="runtime/"+str(p.relative_to(base.MEMOIR))
        ident["code_files"][key]=sha(p)
    ident["code_files"]["source/vilmodel.py"]=fixed["model"]
    ident["code_files"]["source/ops.py"]=fixed["ops"]
    weights = {"h14":ident["config"]["weights"]["h14"], "bundle_assets":assets,
               "memoir":{k:fixed[k] for k in ["weights","features","cfg","t5"]}}
    cfg = dict(ident["config"], arm="h14_cfmem", controller="bundle.make_policy", policy=config,
               weights=weights, candidate_sources=files)
    return dict(config=cfg, config_sha256=digest(cfg), checkpoint_sha256=digest(weights),
                code_files=ident["code_files"], code_sha256=digest(ident["code_files"]))


def evaluate(a):
    out = a.output.resolve()
    ident = identity(a)
    if a.identity_only:
        print(json.dumps(ident))
        return
    split = a.panel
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
    torch.set_num_threads(2)
    env, ids, tours, assets = make_env(a)
    sys.path[:0] = [str(PLAN), str(SCALE)]
    from expert import Expert
    from planner import Pool, ReadBank

    expert = Expert("cuda", SCALE / "config-h14-alone.json")
    reader = ReadBank(expert.features)
    expert.features = reader
    root = a.bundle.resolve()
    sys.path.insert(0, str(root))
    # The environment and the model have unrelated modules called memory.
    sys.modules.pop("memory", None)
    experience = load_file("memory", root / "memory.py")
    policy = load_file("candidate_policy", root / "policy.py")
    assert sys.modules["cmdeploy"].Experience is experience.Experience
    for name in ("world","cmdeploy","memory","evidence","value","paired","cross","forks","signals","goal"):
        assert Path(sys.modules[name].__file__).resolve() == root / (name+".py")
    run = policy.make_policy(ident["config"]["policy"], expert)
    assert callable(run)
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
    with gzip.open(out / "physical-timeline.jsonl.gz", "xt") as trace, torch.inference_mode():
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
                    sweep = policy.Sweep(env.sim, scan, node)
                    maker = SimpleNamespace(buffered_state_dict={}, angle_feat_size=4, sim=sweep)
                    return sweep.attach(type(env).make_candidate(maker, EnvObserverFeatures.blank, scan, node, view))
                r = run(expert, (i, 0), sim, pool, reader, sense, iid, tokens)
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
    done = dict(split=split, batch_size=a.batch, seed=a.seed, replicas=1, panel=a.panel, arm="h14_cfmem",
                expected_instructions=len(ids), completed_instructions=len(ordered), member_ids_sha256=digest(sorted(ids)),
                composite_checkpoint_sha256=ident["checkpoint_sha256"], assets=assets, counts=observed_counts,
                head_counts={}, elapsed_seconds=elapsed,
                peak_reserved_mib=torch.cuda.max_memory_reserved() / 2**20)
    save(out / "complete.json", done)
    print(json.dumps({"instructions": len(ordered), "time": elapsed, "metrics": metrics}), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--panel", choices=["val_unseen"], default="val_unseen")
    p.add_argument("--batch", type=int, choices=[8], default=8)
    p.add_argument("--seed", type=int, choices=[0], default=0)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--bundle", type=Path, required=True)
    p.add_argument("--receipt", type=Path)
    p.add_argument("--identity-only", action="store_true")
    args = p.parse_args()
    if not __debug__ or (not args.identity_only and not args.receipt):
        p.error("Evaluation needs assertions and a preregistration receipt")
    evaluate(args)
