"""Split online sampling from one differentiable, trajectory-wide FarStop update.

Only for frozen encoders and the stage-3 deterministic Router. No model weights
or navigation actions change between collection and loss reconstruction.
"""

import torch
from torch.nn import functional as F
import batch
from anchor_loss import WEIGHT, masked_anchor
from arrival_loss import stop_roles
from continue_train import lr
from fork_plan import RECIPE
from fork_signals import negatives, ranking
from fork_training import exposure
from halfstop_diagnostics import stats_dict
from halfstop_loss import near_ce
from refit import draw, require
from region_stats import region_stats


def hard_stop(logits, slots, roles, times):
    """Max over chronological rows per slot, with the original first-tie gradient."""
    valid = [
        (i, j)
        for i, (j, r, t) in enumerate(zip(slots, roles, times, strict=True))
        if r == -1 and t < 14
    ]
    if not valid or logits.size(1) == 1:
        zero = logits[:, :0].sum()
        return zero, zero.detach(), zero.detach()
    moves = logits[:, 1:]
    forced = torch.isneginf(moves).all(dim=1)
    odds = logits[:, 0] - torch.logsumexp(
        moves.masked_fill(forced[:, None], 0.0), dim=1
    )
    ids = torch.full((len(slots),), -1, dtype=torch.long)
    for i, j in valid:
        ids[i] = j
    ix = ids.to(logits.device, non_blocking=True)
    slot = torch.arange(8, device=logits.device)
    mask = (ix == slot[:, None]) & ~forced
    peak = odds.expand(8, -1).masked_fill(~mask, -torch.inf).max(dim=1).values
    weights = torch.where(slot < 4, RECIPE["teacher_weight"], 1.0)
    return (F.softplus(peak) * weights).sum() / 4, mask.any(1).sum(), (peak >= 0).sum()


def objective(student, reference, valid, slots, times, gold, roles, allowed):
    labels = torch.tensor(gold, dtype=torch.long).to(student.device, non_blocking=True)
    teacher = torch.tensor(slots).to(student.device, non_blocking=True) < 4
    logits = student.masked_fill(~valid, -torch.inf)
    ce, near = near_ce(logits, reference, valid, labels, roles)
    kl, accept = masked_anchor(logits, reference, valid, labels)
    pair = ranking(logits, labels, allowed)
    aux = ce + RECIPE["rank_weight"] * pair + WEIGHT * kl
    loss = (aux * torch.where(teacher, RECIPE["teacher_weight"], 1.0)).sum() / 4
    hard, count, high = hard_stop(logits, slots, roles, times)
    with torch.no_grad():
        pred = logits.argmax(1)
        stats = torch.stack(
            [
                ce.sum(),
                (pred == labels).sum(),
                kl.sum(),
                accept.sum(),
                (accept & (labels == 0)).sum(),
                ((pred == 0) & (labels != 0)).sum(),
                (labels == 0).sum(),
                pair.sum(),
                hard,
                count,
                high,
                *near.unbind(),
                *region_stats(logits, reference, valid, labels, roles).unbind(),
            ]
        )
    return loss + 0.25 * hard, stats


class Rollout:
    def __init__(self, job, layout):
        self.job = job
        self.layout = layout
        self.encoder = None
        self.train_graph = None
        if layout in (
            "policy",
            "replay",
            "throughput",
            "script",
            "kv",
            "policy-script",
        ):
            from router_graph import RouterGraph

            if layout not in ("policy", "policy-script"):
                self.train_graph = RouterGraph(job, True)
            layout = "cached-split" if layout == "throughput" else "dynamic"
        self.cache = layout in ("cache", "dynamic", "cached-graph", "cached-split")
        if layout in ("dynamic", "transfer"):
            from native_shape import Dynamic

            self.encoder = Dynamic(
                job,
                self.layout in ("policy", "replay", "script", "kv", "policy-script"),
            )
        elif layout not in ("batch", "cache"):
            from panels import Encoder

            self.encoder = Encoder(job, layout.removeprefix("cached-"))
        for module in job.net.modules():
            if isinstance(module, torch.nn.Dropout):
                require(not module.p, "stochastic Router")
            if isinstance(module, torch.nn.MultiheadAttention):
                require(not module.dropout, "stochastic attention")

    @torch.no_grad()
    def online(self, live, photos, text, mask, history, slots, t):
        j = self.job
        if self.encoder is not None:
            return self.encoder(live, photos, text, mask, history, slots, t)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            x = batch.features.__wrapped__(
                j.model,
                live,
                j.learner.images[photos],
                text,
                mask,
                history,
                slots,
                t,
                RECIPE["dropout"],
            )
        return x, j.net(x)["f"].masked_fill(~x["gm"], -torch.inf)

    def finish(self, panels, slots, times, gold, roles, allowed):
        j = self.job
        x = batch.stack_batches(panels)
        if self.train_graph:
            student, reference = self.train_graph(x)
        else:
            with torch.no_grad():
                reference = j.anchor(x)["f"]
            student = j.net(x)["f"]
        return objective(
            student, reference, x["gm"], slots, times, gold, roles, allowed
        )

    def advance(self):
        j = self.job
        L = j.learner
        i = j.step + 1
        j.opt.zero_grad(set_to_none=True)
        transition = j.change_mode(i)
        if self.cache:
            from native_shape import freeze_casts

            cache = freeze_casts(j.model)
            if self.layout in ("script", "kv", "policy-script"):
                from frozen_layers import install, LanguageCache

                self.encoder.bank = LanguageCache() if self.layout == "kv" else None
                install(j.model, cache, self.encoder.bank)
            self.cache = False
        if transition:
            require(
                not j.model.training
                and not any(p.requires_grad for p in j.model.parameters()),
                "frozen encoder required",
            )
        for group in j.opt.param_groups:
            group["lr"] = (
                lr(1536 + i, group["name"]) if j.counts[group["name"]] else 0.0
            )
        examples = draw(L.streams[(i - 1) % 2], j.fit)
        require(
            len(examples) == 8 and all(e[0] in j.fit for e in examples), "fit batch"
        )
        counts = exposure(examples, L.geom)
        counts.update(rescues=0, invalid_stops=0)
        states = [batch.State(L.ex.graph_type, s, p[0], h) for s, p, h, _ in examples]
        j.memory.begin(states)
        history = torch.zeros((8, 15, 16, 768), device="cuda")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            text, mask = batch.text_emb.__wrapped__(j.model, [e[3] for e in examples])
        active = list(range(8))
        panels, slots, times, targets, roles, allowed = [], [], [], [], [], []
        for t in range(15):
            live, photos, gold, goals = [], [], [], []
            for k in active:
                s = states[k]
                photos.append(j.memory.enter(k, s, t, L.geom, L.views))
                live.append(s)
                route = examples[k][1]
                y = s.target(L.dist, route, k < 4, t)
                gold.append(j.memory.correct(k, s, y, L.dist, route[-1], k < 4))
                goals.append(route[-1])
            x, logits = self.online(live, photos, text, mask, history, active, t)
            # Retain the exact unpadded width for the random draw.
            noise = torch.empty_like(logits).exponential_(generator=j.action_rng)
            acts = (logits - noise.log()).argmax(1)
            allowed.extend(negatives(live, gold, goals, L.dist))
            roles.extend(stop_roles(live, gold, goals, L.dist))
            panels.append(x)
            slots.extend(active)
            times.extend([t] * len(active))
            targets.extend(gold)
            keep = []
            for k, a, y in zip(active, acts.tolist(), gold, strict=True):
                s = states[k]
                if k < 4:
                    a = y
                elif not a and y and t < 14:
                    counts["invalid_stops"] += int(
                        L.dist[s.scan][s.v][examples[k][1][-1]] >= 3.0
                    )
                if y and a and t < 14:
                    s.move(s.acts[a])
                    keep.append(k)
            active = keep
            if not active:
                break
        counts.update(
            hard_rows=sum(map(bool, allowed)),
            positive_stop=roles.count(1),
            negative_stop=roles.count(-1),
        )
        loss, summary = self.finish(panels, slots, times, targets, roles, allowed)
        loss.backward()
        if transition:
            require(
                all(
                    (p.grad is not None) == p.requires_grad
                    for ps in j.groups.values()
                    for p in ps
                ),
                "gradient scope",
            )
            require(
                all(p.grad is None for p in j.model.parameters()), "frozen gradients"
            )
        norm = torch.nn.utils.clip_grad_norm_(
            j.active_groups["router"], RECIPE["gradient_clip"], error_if_nonfinite=True
        )
        j.opt.step()
        j.step = i
        values = torch.cat([torch.stack([loss.detach(), norm]), summary]).tolist()
        (
            total,
            grad,
            ce,
            correct,
            extra,
            accepted,
            gated,
            premature,
            stops,
            pair,
            hard,
            count,
            high,
            *window,
        ) = values
        counts.update(
            stats_dict(window), hard_far_episodes=int(count), hard_far_high=int(high)
        )
        n = len(slots)
        hits = j.memory.commit()
        j.result.update(
            states=n,
            anchor_kl_sum=extra,
            hard_far_loss_sum=hard,
            anchor_accepted=int(accepted),
            anchor_stop=int(gated),
            premature_top1=int(premature),
            rank_sum=pair,
            **counts,
            **hits,
        )
        return dict(
            loss=total,
            hard_far_loss=hard,
            ce=ce / n,
            accuracy=correct / n,
            states=n,
            grad=grad,
            expert_stops=stops / n,
            ranking=pair / n,
            anchor_kl=extra / n,
            anchor_accepted=int(accepted),
            anchor_stop=int(gated),
            weight=WEIGHT,
            **counts,
            **hits,
        )
