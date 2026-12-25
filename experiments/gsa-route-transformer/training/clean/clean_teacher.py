"""Measure agreement on exactly the same visited states, excluding forced decisions."""

import torch
from anchor_loss import masked_anchor


def paired_loss(student, teacher, noisy, legal, mask, labels):
    if (
        legal.shape != mask.shape
        or noisy.shape != student.shape
        or not torch.equal(legal, mask)
    ):
        raise ValueError("teacher and student must have the same legal actions")
    loss, keep = masked_anchor(student, teacher, legal, labels)
    with torch.no_grad():
        t = teacher.float().masked_fill(~legal, -torch.inf).argmax(1)
        n = noisy.float().masked_fill(~legal, -torch.inf).argmax(1)
        many = legal.sum(1) > 1
        prior = (n == labels) & many
        stats = torch.stack(
            [
                prior.sum(),
                (keep & ~prior).sum(),
                (prior & ~keep).sum(),
                ((t != n) & many).sum(),
                ((t != n) & many & (labels == 0)).sum(),
                ((t != n) & many & (labels != 0)).sum(),
            ]
        )
    return loss, keep, stats
