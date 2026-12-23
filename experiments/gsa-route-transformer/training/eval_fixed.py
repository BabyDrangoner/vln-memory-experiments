"""Use the published B4 rollout unmodified for train_dev and GSA-R2R.

Run with the assembled src directory on PYTHONPATH. The caller supplies the
loaded GRExpert and Route Transformer, the complete checkpoint's SHA-256 and
a dedicated output directory for each combination of weights, split and seed.
"""

import fcntl
import hashlib
import json
import random
import re
from collections import Counter
from pathlib import Path

import gsa_eval as gsa


def dev_plan(ann, roster, split="probe", seed=627):
    """Use the same deterministic per-house sequence in both development panels."""
    if split not in ("probe", "dev") or seed != 627:
        raise ValueError("The train_dev order is fixed at seed 627")
    if gsa.BATCH != 4:
        raise ValueError("Batch size changed")
    body = roster.read_bytes()
    digest = gsa._sha(body)
    if digest != "9e196f2f993188d4078a51c48580bf4e23d4ef2db88b6cde0ba46510d246ae7d":
        raise ValueError("Expected the released 49/6/6 house roster")
    panels = json.loads(body)["panels"]
    fit = set(panels["train_fit"])
    scenes = {s: [] for s in panels["discovery"] + panels["confirm"]}
    if len(fit) != 49 or len(scenes) != 12 or fit.intersection(scenes):
        raise ValueError("Unexpected train_fit / train_dev partition")

    raw = ann.read_bytes()
    ann_sha = gsa._sha(raw)
    if ann_sha != "8ffdfd5a5c5efeef56af7883ebac28d854a64161f1d0a3d0e52ba75086b726b8":
        raise ValueError("Unexpected GSA training annotations")
    ids = set()
    for r in json.loads(raw):
        scan = r["scan"]
        if scan in fit:
            continue
        items = scenes[scan]
        for j, tokens in enumerate(r["instr_encodings"]):
            iid = f"{r['path_id']}_{j}"
            if iid in ids or not tokens or not r["path"]:
                raise ValueError(f"Invalid train_dev instruction {iid}")
            ids.add(iid)
            items.append((iid, r["path"], r["heading"], tokens[:512]))
    if len(ids) != 2890 or min(map(len, scenes.values())) < 16:
        raise ValueError("Incomplete train_dev")
    for items in scenes.values():
        random.Random(seed).shuffle(items)
        if split == "probe":
            del items[16:]

    # Never interleave two tours on one slot. Index zero resets its photo bank.
    pending = iter(scenes.items())
    slots = [None] * gsa.BATCH
    plan = []
    while True:
        before = len(plan)
        for slot, tour in enumerate(slots):
            if tour is None:
                entry = next(pending, None)
                if entry is None:
                    continue
                tour = (*entry, 0)
            scan, rows, j = tour
            plan.append((slot, scan, j, *rows[j]))
            slots[slot] = (scan, rows, j + 1) if j + 1 < len(rows) else None
        if len(plan) == before:
            break
    if len(plan) != (192 if split == "probe" else 2890):
        raise ValueError("Incomplete train_dev schedule")
    return plan, ann_sha, digest


def _dev(ex, net, out, split, seed):
    import fast_val

    ann = gsa.DATA / "annotations/ESA_Dataset/Train/R2R_train_enc.json"
    plan, ann_sha, roster_sha = dev_plan(ann, gsa.ROOT / "src/roster.json", split, seed)
    identity = gsa._identity(
        ex, net, split, seed, 0, ann, ann_sha, 2890, plan, fast_val.terminal.COVER
    )
    identity.update(
        roster_sha256=roster_sha,
        by_scan=dict(Counter(row[1] for row in plan)),
        prefix_per_scan=16 if split == "probe" else None,
    )
    for k in ("batch", "gr", "fast_val"):
        identity["sources"][k] = gsa._sha((gsa.ROOT / "src" / (k + ".py")).read_bytes())
    body = gsa._dump(identity)
    key = gsa._sha(body)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        tag, final = out / "identity.json", out / "metrics.json"
        if tag.is_file():
            if tag.read_bytes() != body:
                raise ValueError(
                    "Changed weights, data or protocol in train_dev directory"
                )
        elif final.exists() or any(out.glob("part-*.json.gz")):
            raise ValueError("Results without their identity")
        else:
            gsa._atomic(tag, body)

        if final.exists():
            metrics = json.loads(final.read_bytes())
            if (
                metrics["identity"] != key
                or metrics["n"] != len(plan)
                or sum(1 for _ in gsa._chunks(out, key, plan)) != len(plan)
            ):
                raise ValueError("Invalid completed train_dev record")
            return metrics
        # rollout replays physical observations from the verified prefix only.
        metrics = fast_val.rollout(ex, net, plan, out, key)
        if metrics["n"] != len(plan) or sum(
            1 for _ in gsa._chunks(out, key, plan)
        ) != len(plan):
            raise ValueError("Incomplete train_dev rollout")
        metrics.update(split=split, seed=seed, batch=gsa.BATCH, identity=key)
        gsa._atomic(final, gsa._dump(metrics))
        return metrics


def evaluate(ex, net, out, split="probe", seed=627, checkpoint_sha=None):
    """Evaluate the exact loaded weights and restore all training flags afterwards."""
    import fast_val

    out = Path(out)
    if not __debug__ or not out.is_absolute() or type(seed) is not int:
        raise ValueError(
            "Use assertions, an absolute results directory and an integer seed"
        )
    if not re.fullmatch("[0-9a-f]{64}", checkpoint_sha or ""):
        raise ValueError("Supply the verified checkpoint SHA-256")
    if split not in ("probe", "dev", *gsa.SPLITS):
        raise ValueError(split)
    if gsa.BATCH != 4 or fast_val.terminal.COVER != dict(
        mode="cover", temperature=2.5, cost=0.03, threshold=0.07
    ):
        raise ValueError("Changed batch or terminal decoder")

    original = ex.identity
    modes = [(m, m.training) for root in (ex.model, net) for m in root.modules()]
    try:
        ex.model.eval()
        net.eval()
        # Do not mutate the pretraining metadata used by the training checkpoint.
        ex.identity = dict(
            original,
            checkpoint_sha256=checkpoint_sha,
            encoder_sha256=gsa._weights(ex.model),
            eval_fixed_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        )
        if split in ("probe", "dev"):
            return _dev(ex, net, out, split, seed)
        return fast_val.run(ex, net, split, seed, out)
    finally:
        ex.identity = original
        for module, mode in modes:
            module.training = mode
