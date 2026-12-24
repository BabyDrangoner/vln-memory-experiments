"""Extra supervision for training rollouts of the existing navigation policy."""

import torch
from torch.nn import functional as F

SUCCESS_M = 3.0
EXCESS_M = 1.0
MARGIN = 0.5


def negatives(states, labels, goals, distances):
    """Compare movement actions against the actual (possibly corrected) label.

    Skip STOP rows. Exclude plausible alternatives within the success region
    or less than a metre worse in total path cost than the supervised move.
    """
    allowed = []
    for state, label, goal in zip(states, labels, goals, strict=True):
        row = []
        allowed.append(row)
        if label == 0:
            continue
        graph = distances[state.scan]
        here = graph[state.v]
        gold = state.acts[label]
        threshold = here[gold] + graph[gold][goal] + EXCESS_M
        for i, vp in enumerate(state.acts[1:], 1):
            if i == label:
                continue
            remaining = graph[vp][goal]
            if remaining >= SUCCESS_M and here[vp] + remaining >= threshold:
                row.append(i)
    return allowed


def ranking(logits, labels, allowed):
    """Return a per-state soft margin loss against the highest-scoring negative."""
    if (
        logits.ndim != 2
        or labels.shape != logits.shape[:1]
        or len(allowed) != len(labels)
    ):
        raise ValueError("Expected aligned logits, targets and negative sets")
    batch, width = logits.shape
    if not any(allowed):
        # Keep a zero gradient path without multiplying padded -inf by zero.
        return logits[:, :0].sum(dim=1, dtype=torch.float32)
    mask = [[False] * width for _ in range(batch)]
    for row, indices in zip(mask, allowed, strict=True):
        for i in indices:
            row[i] = True
    # Build once on the host from the Python states. Never read GPU scores
    # or targets back to the host to select a hard negative.
    valid = torch.tensor(mask, dtype=torch.bool, device="cpu").to(
        device=logits.device, non_blocking=True
    )
    scores = logits.float()
    hard = scores.masked_fill(~valid, -torch.inf).max(dim=1).values
    gold = scores.gather(1, labels[:, None]).squeeze(1)
    skip = ~torch.isfinite(hard) | ~torch.isfinite(gold)
    gap = hard.masked_fill(skip, 0.0) - gold.masked_fill(skip, 0.0)
    return F.softplus(gap + MARGIN).masked_fill(skip, 0.0)


def rescue(state, action, label, goal, distances, already):
    """Permit one corrective move on an early sampled STOP outside the goal region."""
    if action == 0 and label != 0 and not already:
        if distances[state.scan][state.v][goal] >= SUCCESS_M:
            return label, True
    return action, False
