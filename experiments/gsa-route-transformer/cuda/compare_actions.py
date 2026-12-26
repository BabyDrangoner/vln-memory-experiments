"""Fixed-input check of saved policies on all teacher draws of their train_fit window.

Never opens a validation split. Uses only the original observation encoder,
with no dropout or policy sampling. This is not a closed-loop navigation score.
"""

import argparse
from collections import Counter
import copy
import fcntl
import hashlib
import json
import os
from pathlib import Path
import torch

from bench import check, PARENT_SHA, restore, revision, write
from verify import load, same


@torch.no_grad()
def check_actions(job, checkpoints):
    import batch
    from refit import draw

    job.change_mode(job.step + 1)
    learner = job.learner
    nets = []
    for ck in checkpoints:
        check(
            ck["config"]["base"] == job.config and ck["step"] == 320,
            "unexpected base or window",
        )
        net = copy.deepcopy(job.net).requires_grad_(False).eval()
        net.load_state_dict(ck["router"], strict=True)
        nets.append(net)
    scores = [Counter() for _ in nets]
    gaps = [Counter() for _ in nets[1:]]
    changes = [[] for _ in nets[1:]]
    digest = hashlib.sha256()
    for i in range(320):
        examples = draw(learner.streams[i % 2], job.fit)[:4]
        states = [
            batch.State(learner.ex.graph_type, s, p[0], h) for s, p, h, _ in examples
        ]
        job.memory.begin(states)
        history = torch.zeros((4, 15, 16, 768), device="cuda")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            text, tm = batch.text_emb.__wrapped__(job.model, [e[3] for e in examples])
        slots = list(range(4))
        for t in range(15):
            live, photos, gold = [], [], []
            for j in slots:
                s = states[j]
                photos.append(job.memory.enter(j, s, t, learner.geom, learner.views))
                label = s.target(learner.dist, examples[j][1], True, t)
                live.append(s)
                gold.append(label)
                digest.update(
                    json.dumps(
                        [i, t, j, s.scan, s.v, s.acts, label], separators=(",", ":")
                    ).encode()
                )
            with torch.autocast("cuda", dtype=torch.bfloat16):
                x = batch.features.__wrapped__(
                    job.model,
                    live,
                    learner.images[photos],
                    text,
                    tm,
                    history,
                    slots,
                    t,
                    0.0,
                )
            labels = torch.tensor(gold, device="cuda")
            for k, net in enumerate(nets):
                logits = net(x)["f"].masked_fill(~x["gm"], -torch.inf)
                y = logits.argmax(1)
                prob = logits.softmax(1)
                ce = torch.nn.functional.cross_entropy(logits, labels, reduction="sum")
                check(torch.isfinite(ce).item(), "non-finite action loss")
                scores[k].update(
                    states=len(labels),
                    correct=int((y == labels).sum()),
                    ce_total=float(ce),
                    stops=int((y == 0).sum()),
                )
                if k == 0:
                    orig = y
                    baseline = logits
                    dist = prob
                else:
                    err = (dist - prob).abs()
                    gap = gaps[k - 1]
                    different = int((orig != y).sum())
                    if different:
                        for row in (orig != y).nonzero(as_tuple=True)[0].tolist():
                            before = int(orig[row])
                            after = int(y[row])

                            def choice(values, probabilities):
                                return dict(
                                    p_before=probabilities[row, before].item(),
                                    p_after=probabilities[row, after].item(),
                                    logit_before=values[row, before].item(),
                                    logit_after=values[row, after].item(),
                                )

                            changes[k - 1].append(
                                dict(
                                    update=i + 1,
                                    slot=slots[row],
                                    decision=t + 1,
                                    stream="original" if i % 2 == 0 else "augmented",
                                    actions=int(x["gm"][row].sum()),
                                    teacher=gold[row],
                                    before=before,
                                    after=after,
                                    base=choice(baseline, dist),
                                    candidate=choice(logits, prob),
                                )
                            )
                    gap.update(
                        top1_changes=different,
                        tv_sum=0.5 * err.sum().item(),
                    )
                    gap["max_probability_abs"] = max(
                        gap["max_probability_abs"], err.max().item()
                    )
            keep = []
            for j, s, label in zip(slots, live, gold, strict=True):
                if label and t < 14:
                    s.move(s.acts[label])
                    keep.append(j)
            slots = keep
            if not slots:
                break
        job.memory.commit()
        if (i + 1) % 50 == 0:
            print("teacher draws", i + 1, dict(scores[0]), flush=True)
    for ck in checkpoints:
        check(
            same(ck["stream"], [s.state() for s in learner.streams]),
            "end of data streams",
        )
    return dict(
        **revision(),
        parent=PARENT_SHA,
        teacher_examples=1280,
        steps=320,
        decisions=digest.hexdigest(),
        scores=list(map(dict, scores)),
        versus_first=list(map(dict, gaps)),
        changes=changes,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument(
        "--snapshot",
        nargs=2,
        metavar=("FILE", "SHA256"),
        action="append",
        required=True,
    )
    args = p.parse_args()
    check(
        __debug__ and len(args.snapshot) >= 2 and not args.output.exists(),
        "need models and a new output",
    )
    with (Path("/dev/shm") / f"farstop-cuda-{os.getuid()}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        cks = [load(Path(file), sha, PARENT_SHA) for file, sha in args.snapshot]
        result = check_actions(restore(), cks)
        result["snapshots"] = [sha for _, sha in args.snapshot]
        write(args.output, result)
        print(result["versus_first"])
