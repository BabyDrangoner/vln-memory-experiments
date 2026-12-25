"""Matched on-policy training in the existing Router with frozen observations."""

import torch
from halfstop_loss import near_ce
from farstop_loss import FarStop
from halfstop_diagnostics import stats_dict, STAT_NAMES
from region_stats import region_stats
import batch
import continue_train as prior
from refit import draw, require, set_mode
from fork_plan import RECIPE
from fork_training import ForkTrial, exposure
from fork_signals import negatives, ranking
from arrival_loss import stop_roles
from anchor_loss import masked_anchor, WEIGHT


class FarStopTrial(ForkTrial):
    def change_mode(self, i):
        if self.idx == 0:
            return False
        set_mode(self.model, self.net, False)
        self.idx = 0
        self.active_groups = {
            key: [p for p in params if p.requires_grad]
            for key, params in self.groups.items()
        }
        self.counts = {
            key: sum(p.numel() for p in params)
            for key, params in self.active_groups.items()
        }
        require(
            self.counts == dict(router=1864129, graph=0, language=0), "gradient scope"
        )
        return True

    def advance(self):
        i = self.step + 1
        L = self.learner
        self.opt.zero_grad(set_to_none=True)
        transition = self.change_mode(i)
        for pg in self.opt.param_groups:
            pg["lr"] = (
                prior.lr(1536 + i, pg["name"]) if self.counts[pg["name"]] else 0.0
            )
        index = (i - 1) % 2
        examples = draw(L.streams[index], self.fit)
        require(
            len(examples) == 8 and all(e[0] in self.fit for e in examples), "fit batch"
        )
        counts = exposure(examples, L.geom)
        counts.update(
            hard_rows=0, rescues=0, invalid_stops=0, positive_stop=0, negative_stop=0
        )
        states = [batch.State(L.ex.graph_type, s, p[0], h) for s, p, h, _ in examples]
        if self.memory is not None:
            self.memory.begin(states)
        history = torch.zeros((8, 15, 16, 768), device="cuda")
        seq = [e[3] for e in examples]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            text, mask = batch.text_emb.__wrapped__(self.model, seq)
        ctx = text.detach()
        active = list(range(8))
        sums = torch.zeros(9+len(STAT_NAMES), device="cuda")
        n = 0
        far = FarStop(RECIPE["teacher_weight"])
        losses = []
        for t in range(15):
            live, photos, gold = [], [], []
            for j in active:
                s = states[j]
                if self.memory is None:
                    s.enter(L.geom[s.scan][s.v], t)
                    photos.append(L.views[s.scan + "_" + s.v])
                else:
                    photos.append(self.memory.enter(j, s, t, L.geom, L.views))
                live.append(s)
                route = examples[j][1]
                y = s.target(L.dist, route, j < 4, t)
                if self.memory is not None:
                    y = self.memory.correct(j, s, y, L.dist, route[-1], j < 4)
                gold.append(y)
            raw = L.images[photos]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                x = batch.features.__wrapped__(
                    self.model,
                    live,
                    raw,
                    ctx,
                    mask,
                    history,
                    active,
                    t,
                    RECIPE["dropout"],
                )
            require(not history.requires_grad, "panorama history gradients")
            logits = self.net(x)["f"].masked_fill(~x["gm"], -torch.inf)
            labels = torch.tensor(gold, device="cuda")
            goals = [examples[j][1][-1] for j in active]
            allowed = negatives(live, gold, goals, L.dist)
            pair = ranking(logits, labels, allowed)
            counts["hard_rows"] += sum(map(bool, allowed))
            roles = stop_roles(live, gold, goals, L.dist)
            counts["positive_stop"] += roles.count(1)
            counts["negative_stop"] += roles.count(-1)
            with torch.no_grad():
                reference = self.anchor(x)["f"]
            ce,near=near_ce(logits,reference,x["gm"],labels,roles)
            kl, accept = masked_anchor(logits, reference, x["gm"], labels)
            aux = ce + RECIPE["rank_weight"] * pair + WEIGHT * kl
            nt = sum(j < 4 for j in active)
            loss = (RECIPE["teacher_weight"] * aux[:nt].sum() + aux[nt:].sum()) / 4
            with torch.no_grad():
                acts = (
                    logits
                    - torch.empty_like(logits)
                    .exponential_(generator=self.action_rng)
                    .log()
                ).argmax(1)
                sums += torch.stack(
                    [
                        loss.detach(),
                        ce.sum(),
                        (logits.argmax(1) == labels).sum(),
                        kl.sum(),
                        accept.sum(),
                        (accept & (labels == 0)).sum(),
                        ((logits.argmax(1) == 0) & (labels != 0)).sum(),
                        (labels == 0).sum(),
                        pair.sum(),
                        *near.unbind(),
                        *region_stats(logits,reference,x["gm"],labels,roles).unbind(),
                    ]
                )
            losses.append(loss)
            if t < 14:
                far.add(logits, active, roles)
            n += len(active)
            keep = []
            for j, a, y in zip(active, acts.tolist(), gold, strict=True):
                if j < 4:
                    a = y
                elif not a and y and t < 14:
                    s = states[j]
                    goal = examples[j][1][-1]
                    counts["invalid_stops"] += int(L.dist[s.scan][s.v][goal] >= 3.0)
                if y and a and t < 14:
                    s = states[j]
                    s.move(s.acts[a])
                    keep.append(j)
            active = keep
            if not active:
                break
        hard, count, high = far.finish(logits)
        (torch.stack(losses).sum() + 0.25 * hard).backward()
        hard_value = float(hard.detach())
        counts.update(hard_far_episodes=count,hard_far_high=high)
        if text.requires_grad:
            text.backward(ctx.grad)
        if transition:
            # Verify that frozen and unfrozen parameters have the expected gradient state.
            require(
                all(
                    (p.grad is not None) == p.requires_grad
                    for ps in self.groups.values()
                    for p in ps
                ),
                "gradient scope",
            )
            require(
                all(p.grad is None for p in self.model.img_embeddings.parameters()),
                "image gradient",
            )
        norm = torch.nn.utils.clip_grad_norm_(
            [p for ps in self.active_groups.values() for p in ps],
            RECIPE["gradient_clip"],
            error_if_nonfinite=True,
        )
        self.opt.step()
        self.step = i
        (
            total,
            ce_sum,
            correct,
            extra,
            accepted,
            gated_stops,
            premature,
            stops,
            rank_sum, *window
        ) = sums.tolist()
        counts.update(stats_dict(window))
        metrics = dict(
            loss=total+0.25*hard_value, hard_far_loss=hard_value,
            ce=ce_sum / n,
            accuracy=correct / n,
            states=n,
            grad=float(norm),
            expert_stops=stops / n,
            ranking=rank_sum / n,
            anchor_kl=extra / n,
            anchor_accepted=int(accepted),
            anchor_stop=int(gated_stops),
            weight=WEIGHT,
            **counts,
        )
        hits = self.memory.commit()
        metrics.update(hits)
        self.result.update(
            states=n,
            anchor_kl_sum=extra, hard_far_loss_sum=hard_value,
            anchor_accepted=int(accepted),
            anchor_stop=int(gated_stops),
            premature_top1=int(premature),
            rank_sum=rank_sum,
            **counts,
            **hits,
        )
        return metrics
