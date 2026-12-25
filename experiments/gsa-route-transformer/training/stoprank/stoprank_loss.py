"""Pair the endpoint against the strongest earlier STOP, within one train_fit rollout."""

from collections import defaultdict
import torch
import torch.nn.functional as F

RANK_WEIGHT = 0.25
MARGIN = 0.5


class EpisodeRank:
    def __init__(self, expert_weight):
        self.expert_weight = expert_weight
        self.bad = defaultdict(list)
        self.good = {}

    def add(self, logits, slots, roles):
        if (
            logits.ndim != 2
            or len(slots) != logits.shape[0]
            or len(roles) != len(slots)
            or len(set(slots)) != len(slots)
        ):
            raise ValueError("unaligned trajectories")
        indices = [i for i, role in enumerate(roles) if role]
        if not indices:
            return
        # stop_roles excludes forced STOP, padding and ambiguous near-goal moves.
        if logits.shape[1] < 2:
            raise ValueError("missing competing action")
        scores = logits[indices].float()
        odds = scores[:, 0] - torch.logsumexp(scores[:, 1:], dim=-1)
        for n, i in enumerate(indices):
            slot = slots[i]
            if slot in self.good or roles[i] not in (-1, 1):
                raise ValueError("nonterminal endpoint or invalid role")
            if roles[i] == 1:
                self.good[slot] = odds[n]
            else:
                self.bad[slot].append(odds[n])

    def finish(self, logits):
        eligible = [j for j in self.good if self.bad[j]]
        if not eligible:
            return logits[:, :0].float().sum(), 0, 0
        gaps = torch.stack(
            [torch.stack(self.bad[j]).max() - self.good[j] + MARGIN for j in eligible]
        )
        weights = gaps.new_tensor(
            [self.expert_weight if j < 4 else 1.0 for j in eligible]
        )
        return (
            (F.softplus(gaps) * weights).sum() / 4,
            len(eligible),
            int((gaps > 0).sum()),
        )
