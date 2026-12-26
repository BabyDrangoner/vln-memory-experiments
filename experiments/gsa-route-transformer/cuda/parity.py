"""Compare both layouts before the update, always following the unpadded policy.

Uses the original encoder, sampling logits and reference gradients for the
next iteration. This test deliberately does not time or publish a model.
"""

import argparse
import copy
import fcntl
import os
from pathlib import Path

import torch

from bench import (
    check,
    checkpoint_source,
    restore,
    revision,
    tensor_sha,
    write,
    OPTIMIZED,
    PADDED,
)


def reference(job, panels, slots, times, gold, roles, allowed):
    """Original FarStop reduction, one differentiable call per decision time."""
    from anchor_loss import WEIGHT, masked_anchor
    from fork_signals import ranking
    from halfstop_loss import near_ce
    from farstop_loss import FarStop
    from fork_plan import RECIPE

    far = FarStop(RECIPE["teacher_weight"])
    losses = []
    start = 0
    for x in panels:
        last = start + len(x["gm"])
        take = slice(start, last)
        labels = torch.tensor(gold[take], device="cuda")
        logits = job.net(x)["f"].masked_fill(~x["gm"], -torch.inf)
        pair = ranking(logits, labels, allowed[take])
        with torch.no_grad():
            parent = job.anchor(x)["f"]
        ce, _ = near_ce(logits, parent, x["gm"], labels, roles[take])
        kl, _ = masked_anchor(logits, parent, x["gm"], labels)
        aux = ce + RECIPE["rank_weight"] * pair + WEIGHT * kl
        nt = sum(i < 4 for i in slots[take])
        losses.append((RECIPE["teacher_weight"] * aux[:nt].sum() + aux[nt:].sum()) / 4)
        if times[start] < 14:
            far.add(logits, slots[take], roles[take])
        start = last
    hard, _, _ = far.finish(logits)
    return torch.stack(losses).sum() + 0.25 * hard


def measure(job, layout, n):
    import batch
    from fork_plan import RECIPE
    from fast import Rollout

    job.change_mode(job.step + 1)
    base = copy.deepcopy(job.model)
    trial = Rollout(job, layout)
    new_online = trial.online
    new_finish = trial.finish
    old_text = batch.text_emb.__wrapped__
    ref_inputs = []

    def text(model, seq):
        orig, mask = old_text(base, seq)
        fast, valid = old_text(model, seq)
        check(
            torch.equal(orig, fast) and torch.equal(mask, valid),
            "text features drifted",
        )
        return orig, mask

    @torch.no_grad()
    def paired(live, photos, context, mask, history, slots, t):
        if t == 0:
            paired.hist = torch.zeros_like(history)
        rng = torch.cuda.get_rng_state()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            inputs = batch.features.__wrapped__(
                base,
                live,
                job.learner.images[photos],
                context,
                mask,
                paired.hist,
                slots,
                t,
                RECIPE["dropout"],
            )
        after = torch.cuda.get_rng_state()
        torch.cuda.set_rng_state(rng)
        x, pred = new_online(live, photos, context, mask, history, slots, t)
        check(torch.equal(after, torch.cuda.get_rng_state()), "different dropout draws")
        for key in ("tm", "gm", "lm", "d", "a", "dist", "p", "text"):
            check(
                torch.equal(x[key], inputs[key]),
                "changed candidate geometry, mask or text: " + key,
            )
        valid = x["gm"]
        scores = job.net(inputs)["f"].masked_fill(~valid, -torch.inf)
        err = (pred - scores).masked_fill(~valid, 0).abs().max().item()
        counts["max_logit_error"] = max(counts["max_logit_error"], err)
        for k in ("g", "l"):
            delta = (inputs[k] - x[k]).masked_fill(~x[k + "m"][:, :, None], 0.0)
            counts[k + "_max_abs"] = max(
                counts[k + "_max_abs"], delta.abs().max().item()
            )
        counts["different_argmax"] += int((scores.argmax(1) != pred.argmax(1)).sum())
        ref_inputs.append(inputs)
        return x, scores

    def finish(panels, *args):
        # Capture before the reference forward attaches the same parameters
        # to a live autograd graph on the default stream.
        actual, stats = new_finish(panels, *args)
        target = reference(job, ref_inputs, *args)
        params = tuple(job.net.parameters())

        def gradient(loss, keep):
            g = torch.autograd.grad(loss, params, retain_graph=keep)
            return torch.nn.utils.parameters_to_vector(g)

        a = gradient(target, True)
        b = gradient(actual, False)
        counts.update(
            loss_error=abs((target - actual).item()),
            grad_relative=((a - b).norm() / a.norm()).item(),
            grad_max=(a - b).abs().max().item(),
        )
        ref_inputs.clear()
        return target, stats

    rows = []
    trial.online = paired
    trial.finish = finish
    batch.text_emb.__wrapped__ = text
    try:
        for i in range(n):
            counts = dict(
                step=i + 1,
                max_logit_error=0.0,
                different_argmax=0,
                g_max_abs=0.0,
                l_max_abs=0.0,
            )
            m = trial.advance()
            counts.update(states=m["states"], loss=m["loss"])
            rows.append(counts)
            if i % 5 == 0:
                print(counts, flush=True)
    finally:
        batch.text_emb.__wrapped__ = old_text
    return dict(
        **revision(),
        parent=job.parent,
        layout=layout,
        rows=rows,
        router=tensor_sha(job.net.parameters()),
        memory=job.memory.state_dict()["sha256"],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--layout", required=True, choices=OPTIMIZED + PADDED)
    p.add_argument("--steps", type=int, default=24)
    args = p.parse_args()
    check(
        __debug__ and 1 <= args.steps <= 320 and not args.output.exists(),
        "new report required",
    )
    with (Path("/dev/shm") / f"farstop-cuda-{os.getuid()}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        checkpoint_source()
        write(args.output, measure(restore(), args.layout, args.steps))
