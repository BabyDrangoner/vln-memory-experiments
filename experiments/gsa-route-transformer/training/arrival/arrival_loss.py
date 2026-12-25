"""Training-only margin for two unambiguous STOP decisions. No additional student parameters."""

import torch
from torch.nn import functional as F


def stop_roles(states, labels, goals, distances):
    # 1 for the exact endpoint with competing moves, -1 for a valid move
    # outside the success ball, 0 for ambiguous and forced cases.
    result = []
    for s, y, goal in zip(states, labels, goals, strict=True):
        if len(s.acts) <= 1:
            result.append(0)
        elif y == 0 and s.v == goal:
            result.append(1)
        elif y != 0 and distances[s.scan][s.v][goal] >= 3.0:
            result.append(-1)
        else:
            result.append(0)
    return result


def terminal_margin(logits, labels, roles):
    if (
        logits.ndim != 2
        or logits.shape[0] != len(roles)
        or labels.shape != (len(roles),)
    ):
        raise ValueError("unaligned states")
    if logits.shape[1] < 2 or not any(roles):
        return logits[:, :0].sum(dim=1, dtype=torch.float32)
    direction = torch.tensor(roles, dtype=torch.int8, device=logits.device)
    scores = logits.float()
    stop = scores[:, 0]
    move = scores.gather(1, labels[:, None]).squeeze(1)
    best = scores[:, 1:].max(dim=1).values
    negative = torch.where(direction > 0, best, stop)
    positive = torch.where(direction > 0, stop, move)
    skip = (direction == 0) | ~torch.isfinite(negative) | ~torch.isfinite(positive)
    gap = negative.masked_fill(skip, 0) - positive.masked_fill(skip, 0)
    return F.softplus(gap + 0.5).masked_fill(skip, 0)
