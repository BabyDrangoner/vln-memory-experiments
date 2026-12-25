"""Only training labels determine which frozen observation is used for distillation."""

import torch
from anchor_loss import masked_anchor

FIELDS = (
    "noisy_accepted",
    "clean_only",
    "noisy_only",
    "clean_disagree",
    "stop_disagree",
    "move_disagree",
    "clean_accepted",
    "dense_states",
    "other_states",
    "dense_accepted",
    "other_accepted",
    "dense_noisy_accepted",
    "other_clean_accepted",
    "dense_disagree",
    "other_disagree",
)


def row_mask(dense, slots, device):
    if len(set(slots)) != len(slots) or any(i < 0 or i >= len(dense) for i in slots):
        raise ValueError("unknown or repeated trajectory")
    return torch.tensor([dense[i] for i in slots], dtype=torch.bool, device=device)


def paired_loss(student, teacher, noisy, legal, mask, labels, dense):
    if (
        legal.shape != mask.shape
        or noisy.shape != student.shape
        or teacher.shape != noisy.shape
        or not torch.equal(legal, mask)
        or dense.shape != labels.shape
        or dense.dtype != torch.bool
    ):
        raise ValueError("unmatched states, slots or legal actions")
    with torch.no_grad():
        selected = torch.where(dense[:, None], teacher, noisy)
        c = teacher.float().masked_fill(~legal, -torch.inf).argmax(1)
        n = noisy.float().masked_fill(~legal, -torch.inf).argmax(1)
        many = legal.sum(1) > 1
        good = (c == labels) & many
        prior = (n == labels) & many
        diff = (c != n) & many
        flags = [
            prior,
            good & ~prior,
            prior & ~good,
            diff,
            diff & (labels == 0),
            diff & (labels != 0),
            good,
            dense,
            ~dense,
            dense & good,
            ~dense & prior,
            dense & prior,
            ~dense & good,
            dense & diff,
            ~dense & diff,
        ]
        stats = torch.stack(flags).sum(1)
    loss, keep = masked_anchor(student, selected, legal, labels)
    return loss, keep, stats


def check_totals(d):
    return (
        0 < d["dense_accepted"] <= d["dense_states"]
        and 0 < d["other_accepted"] <= d["other_states"]
        and d["dense_states"] + d["other_states"] == d["states"]
        and d["dense_accepted"] + d["other_accepted"] == d["anchor_accepted"]
        and d["dense_accepted"] + d["other_clean_accepted"] == d["clean_accepted"]
        and d["dense_noisy_accepted"] + d["other_accepted"] == d["noisy_accepted"]
        and d["clean_accepted"] - d["noisy_accepted"]
        == d["clean_only"] - d["noisy_only"]
        and d["clean_disagree"] == d["dense_disagree"] + d["other_disagree"]
        and 0 < d["clean_disagree"] == d["stop_disagree"] + d["move_disagree"]
    )
