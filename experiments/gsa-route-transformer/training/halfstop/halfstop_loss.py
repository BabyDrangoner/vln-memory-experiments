"""Use half the parent's STOP probability for ambiguous training moves near a goal."""

import torch
import torch.nn.functional as F


def near_ce(student, reference, valid, labels, roles):
    """Return per-state loss and seven detached sums for eligible states.

    The action at column zero is STOP. Role zero from stop_roles covers both
    near-goal moves and forced STOPs, so require a movement label as well.
    Statistics are count, parent STOP mass, student STOP mass, parent STOP
    probability >= 0.5 count, absolute STOP gap, change from ordinary CE, and target mass.
    """
    if (
        student.ndim != 2
        or student.shape[1] == 0
        or reference.shape != student.shape
        or valid.shape != student.shape
        or valid.dtype != torch.bool
        or labels.shape != student.shape[:1]
        or len(roles) != student.shape[0]
    ):
        raise ValueError("unaligned action rows")

    dtype = torch.float64 if student.dtype == torch.float64 else torch.float32
    scores = student.to(dtype).masked_fill(~valid, -torch.inf)
    base = F.cross_entropy(scores, labels, reduction="none")
    if scores.shape[1] == 1 or 0 not in roles:
        return base, scores.new_zeros(7)

    role = torch.tensor(roles, dtype=torch.int8, device="cpu").to(
        device=scores.device, non_blocking=True
    )
    near = (role == 0) & (labels != 0)
    # A forced STOP has only -inf in its movement columns. Use finite dummy
    # rows before both reductions, so even unused backward branches are safe.
    moves = scores[:, 1:].masked_fill(~near[:, None], 0.0)
    odds = scores[:, 0] - torch.logsumexp(moves, dim=1)
    teacher = reference.detach().to(dtype).masked_fill(~valid, -torch.inf)
    q = teacher.softmax(dim=1)[:, 0]
    move_ce = F.cross_entropy(moves, (labels - 1).clamp_min(0), reduction="none")
    stop_ce = F.binary_cross_entropy_with_logits(odds, 0.5*q, reduction="none")
    loss = torch.where(near, move_ce + stop_ce, base)

    with torch.no_grad():
        p = odds.sigmoid()
        stats = torch.stack(
            (
                near.sum(),
                q.masked_fill(~near, 0.0).sum(),
                p.masked_fill(~near, 0.0).sum(),
                (near & (q >= 0.5)).sum(),
                (p - q).abs().masked_fill(~near, 0.0).sum(),
                (loss - base).sum(),
                0.5*q.masked_fill(~near,0.0).sum(),
            )
        )
    return loss, stats
