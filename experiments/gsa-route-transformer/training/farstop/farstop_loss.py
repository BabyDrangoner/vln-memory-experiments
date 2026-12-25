"""Train against the most confident premature STOP in each sampled or expert route."""

from collections import defaultdict

import torch
import torch.nn.functional as F


class FarStop:
    """One accumulator per rollout batch. Column zero is STOP, padding is -inf."""

    def __init__(self, expert_weight):
        self.expert_weight = expert_weight
        self.rows = defaultdict(list)

    def add(self, logits, slots, roles):
        if (
            logits.ndim != 2
            or logits.shape[1] == 0
            or logits.shape[0] != len(slots)
            or len(slots) != len(roles)
            or len(set(slots)) != len(slots)
            or any(role not in (-1, 0, 1) for role in roles)
        ):
            raise ValueError("unaligned trajectories or invalid STOP roles")
        indices = [i for i, role in enumerate(roles) if role == -1]
        if not indices or logits.shape[1] == 1:
            return
        scores = logits[indices].float()
        moves = scores[:, 1:]
        # stop_roles already skips forced stops. Also guard against a fully
        # padded move row before logsumexp to keep its backward pass finite.
        forced = torch.isneginf(moves).all(dim=1)
        safe_moves = moves.masked_fill(forced[:, None], 0.0)
        odds = scores[:, 0] - torch.logsumexp(safe_moves, dim=1)
        odds = odds.masked_fill(forced, -torch.inf)
        for i, value in zip(indices, odds.unbind(), strict=True):
            self.rows[slots[i]].append(value)

    def finish(self, logits):
        """Return weighted loss, eligible routes, and routes reaching STOP p >= 0.5."""
        if not self.rows:
            return logits[:, :0].float().sum(), 0, 0
        # Pick one step per original slot, using the first one in case of ties.
        peak = torch.stack(
            [torch.stack(values).max(dim=0).values for values in self.rows.values()]
        )
        weights = peak.new_tensor(
            [self.expert_weight if slot < 4 else 1.0 for slot in self.rows]
        )
        eligible = ~torch.isneginf(peak)
        counts = torch.stack((eligible.sum(), (peak >= 0).sum())).tolist()
        return (F.softplus(peak) * weights).sum() / 4, counts[0], counts[1]
