"""Supervision-gated forward KL on the same legal actions and encoded observations."""

from copy import deepcopy
import torch
from teacher import kd_loss

TEMP = 2.0
WEIGHT = 1.0


def frozen_parent(router):
    return deepcopy(router).requires_grad_(False).eval()


def masked_anchor(student, reference, valid, labels):
    if (
        student.ndim != 2
        or reference.shape != student.shape
        or valid.shape != student.shape
        or labels.shape != student.shape[:1]
        or valid.dtype != torch.bool
    ):
        raise ValueError("inconsistent action panel")
    eligible = (
        reference.detach().float().masked_fill(~valid, -torch.inf).argmax(1) == labels
    ) & (valid.sum(1) > 1)
    loss = kd_loss(student, reference, valid, labels, TEMP)
    return loss.masked_fill(~eligible, 0.0), eligible
