"""Verify a completed hybrid run and compare Routers on 128 seen teacher trajectories."""

import argparse
import copy
import hashlib
import json
import random
import sys
from collections import Counter
from contextlib import closing
from pathlib import Path

import numpy as np
import torch
from compare import equal
from monitor import digest, marker, rows, summary, write_csv

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "mps"))
import train_mps as packed  # noqa: E402

ck = packed.checkpoint
base = packed.base


def snapshots(run, trial, cfg, markers):
    from tour_train import TourMemory

    models = {0: copy.deepcopy(trial.anchor).eval()}
    panel = []
    audit = []
    data = trial.data
    cursor = 0
    for m in markers:
        step = m["step"]
        for i in range(cursor, step):
            examples = data.draw(i % 2)
            if i % 2 == 0 and i < 64:
                panel.extend(examples[:4])
        cursor = step
        state = torch.load(
            run / f"step-{step:08d}" / "state.pt", weights_only=True, map_location="cpu"
        )
        ck.check(state, cfg, step)
        if not equal(state["sampler"], data.state_dict()):
            raise ValueError(f"sampler replay differs at {step}")
        if not equal(state["anchor"], trial.anchor.state_dict()):
            raise ValueError(f"initial Router differs at {step}")
        memory = TourMemory(data.fit)
        memory.load_state_dict(state["memory"])
        photos = state["memory"]["photos"]
        if any(data.views[s + "_" + v] != idx for s, v, _, idx, _, _ in photos):
            raise ValueError("memory row changed")
        models[step] = copy.deepcopy(trial.anchor).eval()
        models[step].load_state_dict(state["router"], strict=True)
        audit.append(
            dict(**m, panoramas=len(photos), memory_sha256=state["memory"]["sha256"])
        )
    ck.restore(run, trial, cfg, markers[-1]["sha256"])
    if not equal(ck.snapshot(trial, cfg), state):
        raise ValueError("full checkpoint differs after restore")
    if len(panel) != 128:
        raise ValueError("need the first 32 original batches")
    return models, panel, audit


def accumulate(counter, logits, labels, roles):
    ce = torch.nn.functional.cross_entropy(logits, labels, reduction="sum")
    if not torch.isfinite(ce):
        raise ValueError("non-finite cross entropy")
    pred = logits.argmax(1)
    correct = pred == labels
    move = labels != 0
    end = roles == 1
    far = roles == -1
    counter.update(
        states=len(labels),
        correct=int(correct.sum()),
        ce=ce.item(),
        move=int(move.sum()),
        move_correct=int((correct & move).sum()),
        endpoints=int(end.sum()),
        endpoint_stop=int(((pred == 0) & end).sum()),
        far=int(far.sum()),
        far_stop=int(((pred == 0) & far).sum()),
    )


@torch.no_grad()
def probe(trial, models, panel):
    from mac_trial import GraphMap, stop_roles

    scores = {step: Counter() for step in models}
    batch = trial.batch
    trial.encoder.eval()
    for offset in range(0, len(panel), 8):
        examples = panel[offset : offset + 8]
        agents = [batch.State(GraphMap, s, route[0], h) for s, route, h, _ in examples]
        slots = list(range(8))
        history = torch.zeros((8, 15, 16, 768), device=trial.device)
        text, mask = batch.text_emb(trial.encoder, [e[3] for e in examples])
        for t in range(15):
            live, photos, gold, goals = [], [], [], []
            for j in slots:
                s = agents[j]
                route = examples[j][1]
                s.enter(trial.geom[s.scan][s.v], t)
                photos.append(trial.data.views[s.scan + "_" + s.v])
                live.append(s)
                gold.append(s.target(trial.dist, route, True, t))
                goals.append(route[-1])
            raw = batch.asgpu(trial.data.photos(photos))
            x = batch.features(
                trial.encoder, live, raw, text, mask, history, slots, t, 0.0
            )
            labels = torch.tensor(gold)
            roles = torch.tensor(stop_roles(live, gold, goals, trial.dist))
            for step, net in models.items():
                logits = net(x)["f"].masked_fill(~x["gm"], -torch.inf)
                accumulate(scores[step], logits, labels, roles)
            # The prediction never changes the next input.
            keep = []
            for j, y in zip(slots, gold, strict=True):
                if y and t < 14:
                    s = agents[j]
                    s.move(s.acts[y])
                    keep.append(j)
            slots = keep
            if not slots:
                break
    return [
        dict(
            step=k,
            **s,
            ce_per_state=round(s["ce"] / s["states"], 7),
            action_accuracy_pct=round(100 * s["correct"] / s["states"], 4),
        )
        for k, s in scores.items()
    ]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in (
        "runtime",
        "data",
        "features",
        "weights",
        "candidates",
        "run",
        "report",
    ):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument(
        "--sha256", required=True, help="expected digest of the final checkpoint"
    )
    args = p.parse_args()
    run = args.run.resolve()
    if args.report.resolve().is_relative_to(run) or args.report.exists():
        p.error("report must be a new directory outside the run")
    identity = json.loads((run / "identity.json").read_bytes())
    args.seed = identity["sampler"]["seed"]
    args.device = "mps"
    args.router_device = "cpu"
    args.limit = 0
    sources = base.runtime(args.runtime)
    from mac_trial import Trial

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    with ck.run_directory(run, identity, args.sha256):
        group = rows(run)
        markers = [marker(f) for f in sorted(run.glob("step-*"))]
        if (
            not markers
            or len(group) != markers[-1]["step"]
            or markers[-1]["sha256"] != args.sha256
        ):
            raise ValueError("training log or final checkpoint mismatch")
        print("Checking assets and rebuilding train_fit sampler", flush=True)
        assets = base.verify(args.data, args.weights, args.features)
        with closing(base.TrainingData(args.data, args.features, 0, args.seed)) as data:
            cfg = packed.identity(args, data, assets, sources)
            if cfg != identity:
                raise ValueError("run configuration differs")
            trial = Trial(args, data)
            packed.prepare(trial, "cpu")
            models, panel, audit = snapshots(run, trial, cfg, markers)
            print(
                "Verified sampler and restored full state. Replaying teacher actions.",
                flush=True,
            )
            results = probe(trial, models, panel)
            panel_bytes = json.dumps(
                [(s, r, h, t.tolist()) for s, r, h, t in panel], separators=(",", ":")
            ).encode()
            details = dict(
                identity_sha256=digest(run / "identity.json"),
                panel_sha256=hashlib.sha256(panel_bytes).hexdigest(),
                train_fit_teacher_examples=len(panel),
                full_restore_step=trial.step,
                updates_above_clip=sum(
                    r["grad_norm"] > cfg["recipe"]["clip"] for r in group
                ),
                train_fit_views=len(data.views),
                summary=summary(group),
                logs=[
                    dict(bytes=f.stat().st_size, sha256=digest(f))
                    for f in sorted(run.glob("metrics-*.jsonl"))
                ],
            )
    args.report.mkdir(parents=True)
    write_csv(args.report / "checkpoints.csv", audit)
    write_csv(args.report / "fixed-probe.csv", results)
    write_csv(
        args.report / "windows.csv",
        [summary(group[i : i + 100]) for i in range(0, len(group), 100)],
    )
    write_csv(
        args.report / "streams.csv",
        [
            dict(stream=src, **summary([r for r in group if r["stream"] == src]))
            for src in ("train_fit", "aug_fit")
        ],
    )
    ck.write_json(args.report / "audit.json", details)
    print(json.dumps(results[-1], sort_keys=True))


if __name__ == "__main__":
    main()
