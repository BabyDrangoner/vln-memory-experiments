"""FarStop objective on fresh train_fit rollouts. Requires the verified runtime."""

import torch

from anchor_loss import frozen_parent, masked_anchor, WEIGHT
from arrival_loss import stop_roles
from farstop_loss import FarStop
from fork_plan import RECIPE
from fork_signals import negatives, ranking
from gr import GraphMap, load_encoders
from halfstop_loss import near_ce
from tour_train import TourMemory

from mac_device import batches, router
from mac_geometry import load_geometry

LR = 1e-5
FAR_WEIGHT = 0.25


class Trial:
    def __init__(self, args, data):
        self.device = args.device
        self.data = data
        self.geom, self.dist = load_geometry(
            args.data / "connectivity_full", data.fit, candidates=args.candidates
        )
        self.batch = batches(args.device)
        self.memory = TourMemory(data.fit)
        self.encoder = load_encoders(
            args.weights, args.runtime / "scale/bert-config.json", args.device
        )
        self.net = router(args.device)
        self.anchor = frozen_parent(self.net)
        self.opt = torch.optim.AdamW(
            self.net.parameters(), lr=LR, weight_decay=0.01, foreach=False, fused=False
        )
        self.action_rng = torch.Generator().manual_seed(args.seed)
        self.step = 0
        self.frozen = sum(p.numel() for p in self.encoder.parameters())
        self.trainable = sum(
            p.numel() for p in self.net.parameters() if p.requires_grad
        )
        if (self.frozen, self.trainable) != (177927170, 1864129):
            raise ValueError(
                f"Unexpected encoder/Router sizes: {self.frozen}/{self.trainable}"
            )

    def advance(self):
        self.opt.zero_grad(set_to_none=True)
        stream = self.step % 2
        examples = self.data.draw(stream)
        states = [self.batch.State(GraphMap, s, p[0], h) for s, p, h, _ in examples]
        self.memory.begin(states)
        history = torch.zeros((8, 15, 16, 768), device=self.device)
        text, mask = self.batch.text_emb(self.encoder, [e[3] for e in examples])
        active = list(range(8))
        far = FarStop(RECIPE["teacher_weight"])
        losses = []
        n = correct = accepted = 0
        for t in range(RECIPE["horizon"]):
            live, photos, gold, goals = [], [], [], []
            for j in active:
                s = states[j]
                route = examples[j][1]
                live.append(s)
                goals.append(route[-1])
                photos.append(self.memory.enter(j, s, t, self.geom, self.data.views))
                y = s.target(self.dist, route, j < 4, t)
                gold.append(self.memory.correct(j, s, y, self.dist, route[-1], j < 4))
            raw = self.batch.asgpu(self.data.photos(photos))
            x = self.batch.features(
                self.encoder,
                live,
                raw,
                text,
                mask,
                history,
                active,
                t,
                RECIPE["dropout"],
            )
            # Keep autograd through this copy. Small ragged losses use CPU for
            # isneginf and synchronous construction of variable-length masks.
            valid = x["gm"].cpu()
            logits = self.net(x)["f"].cpu().masked_fill(~valid, -torch.inf)
            with torch.no_grad():
                reference = self.anchor(x)["f"].cpu()
            labels = torch.tensor(gold)
            roles = stop_roles(live, gold, goals, self.dist)
            pair = ranking(logits, labels, negatives(live, gold, goals, self.dist))
            ce, _ = near_ce(logits, reference, valid, labels, roles)
            kl, accept = masked_anchor(logits, reference, valid, labels)
            aux = ce + RECIPE["rank_weight"] * pair + WEIGHT * kl
            nt = sum(j < 4 for j in active)
            losses.append(
                (RECIPE["teacher_weight"] * aux[:nt].sum() + aux[nt:].sum()) / 4
            )
            if t < 14:
                far.add(logits, active, roles)
            with torch.no_grad():
                noise = torch.empty_like(logits).exponential_(generator=self.action_rng)
                actions = (logits - noise.log()).argmax(1).tolist()
                correct += int((logits.argmax(1) == labels).sum())
                accepted += int(accept.sum())
            n += len(active)
            keep = []
            for j, action, y in zip(active, actions, gold, strict=True):
                if j < 4:
                    action = y
                if y and action and t < 14:
                    s = states[j]
                    s.move(s.acts[action])
                    keep.append(j)
            active = keep
            if not active:
                break

        hard, count, high = far.finish(logits)
        loss = torch.stack(losses).sum() + FAR_WEIGHT * hard
        if not torch.isfinite(loss):
            raise FloatingPointError("nonfinite FarStop loss")
        loss.backward()
        params = list(self.net.parameters())
        if any(p.grad is None for p in params) or any(
            p.grad is not None for p in self.encoder.parameters()
        ):
            raise ValueError("unexpected gradient scope")
        norm = torch.nn.utils.clip_grad_norm_(
            params, RECIPE["gradient_clip"], error_if_nonfinite=True, foreach=False
        )
        previous = torch.nn.utils.parameters_to_vector(params).detach()
        self.opt.step()
        with torch.no_grad():
            delta = (
                (torch.nn.utils.parameters_to_vector(params) - previous).norm().item()
            )
        if not 0 < delta < float("inf"):
            raise FloatingPointError("invalid Router update")
        self.step += 1
        return dict(
            step=self.step,
            stream=("train_fit", "aug_fit")[stream],
            states=n,
            loss=loss.item(),
            accuracy=correct / n,
            anchor_accepted=accepted,
            hard_far_loss=hard.item(),
            hard_far_episodes=count,
            hard_far_high=high,
            grad_norm=norm.item(),
            update_l2=delta,
            **self.memory.commit(),
        )
