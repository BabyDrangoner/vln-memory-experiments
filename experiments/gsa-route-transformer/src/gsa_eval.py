"""Ordered, resumable GSA-R2R evaluation for a fitted GR-DUET Route Transformer.

Call run(expert, net, split, seed, out, limit=0) with the frozen policy. A batch
contains up to four independent scan tours. As in the IR2R B4 driver the policy
forward is unpadded and runs one active slot at a time. No training split here.
"""
from collections import Counter
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace
import fcntl
import gzip
import hashlib
import json
import os
import random
import sys
import time

_DOMAINS = ("Residential_Basic", "Non-residential_Basic", "Non-residential_Scene")
_USERS = ("child", "keith", "moira", "rachel", "sheldon")
VAL_SPLITS = tuple("Validation_" + x for x in _DOMAINS)
TEST_SPLITS = tuple("Test_" + x for x in _DOMAINS) + tuple("Test_Residential_User_" + x for x in _USERS)
SPLITS = VAL_SPLITS + TEST_SPLITS
VALIDATION_SPLITS = VAL_SPLITS
BATCH = 4
CHUNK = 32
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "datasets/R2R"
CONN = DATA / "connectivity_full"


def _dump(obj):
    return json.dumps(obj, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":")).encode()


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _atomic(dst, data):
    tmp = dst.with_name(dst.name + ".tmp")
    with tmp.open("wb") as fp:
        fp.write(data)
        fp.flush()
        os.fsync(fp.fileno())
    os.replace(tmp, dst)


def _panel(split, seed, limit):
    if split not in SPLITS or type(seed) is not int or type(limit) is not int or limit < 0:
        raise ValueError((split, seed, limit))
    parts = split.split("_")
    folder = DATA.joinpath("annotations/ESA_Dataset", *parts[:3])
    if len(parts) == 4:
        ann = folder / (parts[3] + ".json")
    else:
        ann, = folder.glob("*.json")
    raw = ann.read_bytes()
    scans, ids = {}, set()
    for r in json.loads(raw):
        scan = r["scan"]
        if Path(scan).name != scan or not scan or not r["path"]:
            raise ValueError("Invalid scan or empty reference")
        for j, (text, tokens) in enumerate(zip(r["instructions"], r["instr_encodings"], strict=True)):
            iid = f"{r['path_id']}_{j}"
            if iid in ids or not tokens:
                raise ValueError((split, scan, iid, "duplicate ID or missing tokens"))
            ids.add(iid)
            scans.setdefault(scan, []).append((iid, r["path"], r["heading"], tokens[:512]))
    if not ids:
        raise ValueError("Empty evaluation split")
    # GSAR2RNavBatch seeds Python anew inside the per-scan loop.
    for items in scans.values():
        random.Random(seed).shuffle(items)
    pending = iter(scans.items())
    slots = [None] * BATCH
    plan = []
    while len(plan) < (min(limit, len(ids)) if limit else len(ids)):
        for slot in range(BATCH):
            if slots[slot] is None:
                tour = next(pending, None)
                if tour is None:
                    continue
                slots[slot] = (*tour, 0)
            scan, items, j = slots[slot]
            plan.append((slot, scan, j, *items[j]))
            slots[slot] = (scan, items, j + 1) if j + 1 < len(items) else None
            if len(plan) == limit:
                break
    return ann, _sha(raw), len(ids), plan


def _weights(net):
    digest = hashlib.sha256()
    for name, tensor in sorted(net.state_dict().items()):
        digest.update(_dump([name, str(tensor.dtype), list(tensor.shape)]))
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def _identity(expert, net, split, seed, limit, ann, ann_sha, total, plan, decoder):
    # The Expert constructor verifies the pinned GR-DUET and feature files once.
    modules = ("env", "evaluate", "collector", "terminal", "planner", "model", "expert",
               "gsa_env", "utils.data", "nav_src.envs.eval_utils", "MatterSim")
    sources = {name: _sha(Path(sys.modules[name].__file__).read_bytes()) for name in modules}
    sources["gsa_eval"] = _sha(Path(__file__).read_bytes())
    scans = {row[1] for row in plan}
    if not scans <= set((CONN / "scans.txt").read_text().split()):
        raise ValueError("Missing GSA scans in connectivity_full/scans.txt")
    files = [ann, CONN / "scans.txt"] + [CONN / (scan + "_connectivity.json") for scan in sorted(scans)]
    assets = {str(p.relative_to(DATA)): (ann_sha if p == ann else _sha(p.read_bytes())) for p in files}
    manifest = ROOT / "gsa-data.json"
    if manifest.is_file():
        pinned = json.loads(manifest.read_bytes())["hashes"]
        for k, sha in assets.items():
            if not k.endswith("/scans.txt") and pinned[k] != sha:
                raise ValueError("GSA data changed: " + k)
    return dict(split=split, seed=seed, batch=BATCH, limit=limit, stage=3, decoder=decoder,
                total=total, n=len(plan), chunk_size=CHUNK, backbone=expert.identity, sources=sources,
                assets=assets, order_sha256=_sha(_dump([r[:4] for r in plan])),
                router_sha256=_weights(net), torch=str(sys.modules["torch"].__version__))


def _chunks(out, key, plan):
    """Only complete, atomically published, digest-checked chunks are eligible."""
    n = 0
    for file in sorted(out.glob("part-*.json.gz")):
        data = file.read_bytes()
        if file.name != f"part-{n:08d}-{_sha(data)}.json.gz":
            raise ValueError("Unexpected order or changed chunk: " + str(file))
        chunk = json.loads(gzip.decompress(data))
        rows = chunk["rows"]
        if chunk["identity"] != key or len(rows) != min(CHUNK, len(plan) - n):
            raise ValueError("Wrong evaluation identity or partial chunk")
        for rec in rows:
            if (rec["slot"], rec["scan"], rec["index"], rec["iid"]) != plan[n][:4]:
                raise ValueError("Changed schedule at instruction " + str(n))
            n += 1
            yield rec


def _restore(robot, pool, reader, sense, rec, Physical):
    """Re-execute logged movement and acquisition in an unfinished scan only.

    The simulator starts at the instruction start, not at the archived photo.
    The policy is never invoked and no completed instruction is rescored.
    """
    replay = []
    motion = Physical(robot, pool, replay, Counter())
    events = rec["events"]
    for i, e in enumerate(events):
        if e["event"] == "actual_graph_action":
            motion.drive(e["to"], e["decision"])
        elif e["event"] == "physical_panorama":
            nxt = events[i + 1]
            assert nxt["event"] == "memory_forward" and nxt["source_iid"] == rec["iid"]
            pool.acquire(robot, reader, sense, rec["iid"], nxt["source_step"], replay)
        else:
            continue
        if _dump(replay[-1]) != _dump(e):
            raise ValueError("Physical replay mismatch at " + rec["iid"])
    if motion.path != rec["paths"]:
        raise ValueError("Trajectory mismatch at " + rec["iid"])


def _score(rollout, ref, scorer):
    # Use Memoir's actual _eval_item, including _get_nearest, path flattening,
    # strict three-metre success, reference length for SPL and DTW on all edges.
    s = scorer._eval_item(rollout["scan"], rollout["paths"], ref)
    assert int(s["trajectory_steps"]) == rollout["counts"].get("physical_edges", 0)
    return {name: float(s[src]) for name, src in (("sr", "success"), ("spl", "spl"),
            ("ndtw", "nDTW"), ("tl", "trajectory_lengths"), ("ne", "nav_error"))}


def _run(expert, net, out, plan, key):
    import networkx as nx
    import numpy as np
    import torch
    from utils.data import load_nav_graphs, new_simulator
    from gsa_env import GSAR2RNavBatch
    from planner import Pool, Physical, ReadBank
    import evaluate
    import terminal

    @lru_cache(maxsize=BATCH)
    def scorer(scan):
        graph = load_nav_graphs(str(CONN), [scan])[scan]
        obj = GSAR2RNavBatch.__new__(GSAR2RNavBatch)
        obj.shortest_distances = {scan: dict(nx.all_pairs_dijkstra_path_length(graph, weight="weight"))}
        return obj

    scores, calls, history = [], 0, {}
    for rec in _chunks(out, key, plan):
        scores.append(rec["score"])
        calls += rec["counts"]["queries"]
        slot = rec["slot"]
        if rec["index"] == 0:
            history[slot] = []
        history[slot].append(rec)
    done = len(scores)
    pools = {}
    robots = [new_simulator(str(CONN)) for _ in range(BATCH)] if done < len(plan) else []
    sensor = new_simulator(str(CONN)) if robots else None
    blank = np.zeros((36, 1), np.float32)
    original = expert.features
    reader = original if isinstance(original, ReadBank) else ReadBank(original)
    if reader.permitted is not None:
        raise RuntimeError("Outstanding panorama access")
    start = time.monotonic()
    pending = []
    restored = set()

    def progress():
        p = dict(completed=len(scores), total=len(plan), resumed=done, seconds=time.monotonic()-start,
                 identity=key)
        _atomic(out / "progress.json", _dump(p))
        print("GSA", out.name, f"{len(scores)}/{len(plan)}", f"{p['seconds']:.1f}s", flush=True)

    expert.features = reader
    was_training = net.training
    model_mode = expert.model.training
    try:
        expert.text.cache_clear()
        expert.graphs.clear()
        net.eval()
        expert.model.eval()
        progress()
        with torch.inference_mode(), evaluate.intercept(expert.model, net, 3) as info:
            for slot, scan, index, iid, ref, heading, tokens in plan[done:]:
                robot = robots[slot]

                def sense(node, view):
                    state = robot.getState()[0]
                    assert state.scanId == scan and state.location.viewpointId == node and state.viewIndex == view
                    maker = SimpleNamespace(buffered_state_dict={}, angle_feat_size=4, sim=sensor)
                    return GSAR2RNavBatch.make_candidate(maker, blank, scan, node, view)

                if index == 0 or slot not in restored:
                    pool = pools[slot] = Pool(scan, f"{key}/{slot}/{scan}")
                    if index:
                        past = history[slot]
                        assert len(past) == index and all(r["scan"] == scan for r in past)
                        for record in past:
                            # Only the original start and heading are replay inputs.
                            robot.newEpisode([scan], [record["paths"][0][0]], [record["heading"]], [0.])
                            _restore(robot, pool, reader, sense, record, Physical)
                    restored.add(slot)
                    history.pop(slot, None)
                pool = pools[slot]
                assert pool.scan == scan
                robot.newEpisode([scan], [ref[0]], [heading], [0.])
                result = terminal.run(expert, (slot, 0), robot, pool, reader, sense, iid, tokens,
                                      decoder=terminal.COVER)
                assert result["scan"] == scan and result["iid"] == iid
                assert result["paths"][-1][-1] == robot.getState()[0].location.viewpointId
                score = _score(result, ref, scorer(scan))
                scores.append(score)
                calls += result["counts"]["queries"]
                pending.append(dict(**result, slot=slot, index=index, heading=heading, score=score))
                if len(pending) == CHUNK or len(scores) == len(plan):
                    assert not any(info["head_calls"].values())
                    data = gzip.compress(_dump(dict(identity=key, rows=pending)), compresslevel=2, mtime=0)
                    offset = len(scores) - len(pending)
                    _atomic(out / f"part-{offset:08d}-{_sha(data)}.json.gz", data)
                    pending.clear()
                    progress()
                elif len(scores) == done + 4:
                    print("GSA", out.name, "first four new instructions finished", flush=True)
            assert not any(info["head_calls"].values())
    finally:
        expert.features = original
        expert.text.cache_clear()
        expert.graphs.clear()
        net.train(was_training)
        expert.model.train(model_mode)
        scorer.cache_clear()
    metrics = {k: float(np.mean([r[k] for r in scores])) * (100 if k in ("sr", "spl", "ndtw") else 1)
               for k in ("sr", "spl", "ndtw", "tl", "ne")}
    return dict(n=len(scores), **metrics, queries=calls, head_calls=info["head_calls"])


def run(expert, net, split, seed, out, limit=0):
    """Evaluate one split, or resume its exact committed prefix in the same directory."""
    if not __debug__:
        raise RuntimeError("Assertions are required")
    ann, ann_sha, total, plan = _panel(split, seed, limit)
    sys.path[:0] = [str(p) for p in (ROOT/"scale", ROOT/"Memoir") if str(p) not in sys.path]
    import env, evaluate, terminal, model, gsa_env
    assert env.ROOT == ROOT and isinstance(net, model.Router)
    ident = _identity(expert, net, split, seed, limit, ann, ann_sha, total, plan, terminal.COVER)
    body = _dump(ident)
    key = _sha(body)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "run.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        tag = out / "identity.json"
        complete = out / "metrics.json"
        if tag.exists():
            if tag.read_bytes() != body:
                raise ValueError("Refusing changed model, data, code, seed or limit")
        elif complete.exists() or any(out.glob("part-*.json.gz")):
            raise ValueError("Missing identity for existing results")
        else:
            _atomic(tag, body)
        if complete.exists() and sum(1 for _ in _chunks(out, key, plan)) != len(plan):
            raise ValueError("Missing completed trajectory chunks")
        metrics = dict(split=split, seed=seed, batch=BATCH, limit=limit, identity=key,
                       **_run(expert, net, out, plan, key))
        encoded = _dump(metrics)
        if complete.exists() and complete.read_bytes() != encoded:
            raise ValueError("Previously recorded metrics do not match trajectory chunks")
        if not complete.exists():
            _atomic(complete, encoded)
        return metrics
