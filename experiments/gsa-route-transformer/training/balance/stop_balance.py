"""Reweight unambiguous move and stop rows before combining with the unchanged training loss."""

import torch
from arrival_loss import terminal_margin


def reweighted(logits, labels, roles, move_ratio):
    if move_ratio not in (0.0, 1.0 / 7):
        raise ValueError("unregistered move ratio")
    values = terminal_margin(logits, labels, roles)
    weights = torch.tensor(
        [move_ratio if role < 0 else 1.0 for role in roles],
        dtype=values.dtype,
        device=values.device,
    )
    return values * weights
