"""Frozen pretrained GR-DUET supervision, used only inside the training loop."""

import math

import torch
from torch import nn


class _Prediction(nn.Module):
    """Same parameter names and LayerNorm epsilon as pretrain/model/vilmodel.py."""

    def __init__(self, input_size):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_size, 768),
            nn.ReLU(),
            nn.LayerNorm(768, eps=1e-12),
            nn.Linear(768, 1),
        )

    def forward(self, h):
        return self.net(h)


class FrozenActions(nn.Module):
    """Score the same compact STOP + destination actions as the student.

    The caller verifies the GR-DUET asset and supplies features produced by
    its original, frozen encoders. The three heads never enter the policy.
    """

    def __init__(self, path):
        super().__init__()
        # Avoid consuming the student's RNG stream when enabling distillation.
        with torch.device("meta"):
            self.global_sap_head = _Prediction(768)
            self.local_sap_head = _Prediction(768)
            self.sap_fuse_linear = _Prediction(1536)
        heads = tuple("bert." + name + "." for name, _ in self.named_children())
        raw = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        params = {
            key.removeprefix("bert."): value
            for key, value in raw.items()
            if key.startswith(heads)
        }
        self.load_state_dict(params, strict=True, assign=True)
        self.float().requires_grad_(False).eval()

    @torch.no_grad()
    def forward(self, x):
        with torch.autocast(x["g"].device.type, enabled=False):
            g, local = x["g"].float(), x["l"].float()
            gate = self.sap_fuse_linear(torch.cat([g[:, 0], local[:, 0]], -1)).sigmoid()
            global_scores = self.global_sap_head(g).squeeze(-1) * gate
            local_scores = self.local_sap_head(local).squeeze(-1) * (1 - gate)
            # batch.State.fill builds a one-hot row for STOP and direct actions,
            # and links all visited neighbors for a remote destination. Sum the
            # backtracking scores before softmax, without normalizing by degree.
            local_scores = local_scores.masked_fill(~x["lm"], 0.0)
            aligned = torch.bmm(x["a"].float(), local_scores.unsqueeze(-1))
            scores = global_scores + aligned.squeeze(-1)
            return scores.masked_fill(~x["gm"], -torch.inf)


def kd_loss(student_logits, teacher_logits, valid, labels, temperature=2.0):
    """Return per-state T² KL(teacher || student) where the teacher agrees with the expert.

    Keep the original CE on every state. Include only real candidates in both
    distributions. A state with no real action or only STOP contributes zero KL.
    """
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("Distillation temperature must be finite and positive")
    if (
        student_logits.shape != valid.shape
        or teacher_logits.shape != valid.shape
        or valid.ndim != 2
        or valid.dtype != torch.bool
        or labels.shape != valid.shape[:1]
    ):
        raise ValueError(
            "Expected aligned [batch, actions] logits/mask and [batch] labels"
        )

    def log_probs(z):
        # A finite sentinel avoids both 0 * -inf and -inf - -inf on padding.
        z = (z.float() / temperature).masked_fill(
            ~valid, torch.finfo(torch.float32).min
        )
        return z.log_softmax(dim=-1)

    teacher = log_probs(teacher_logits.detach())
    student = log_probs(student_logits)
    agreed = (teacher.argmax(-1) == labels) & valid.any(dim=-1)
    kl = (teacher.exp() * (teacher - student)).sum(-1).clamp_min(0)
    return (kl * temperature**2).masked_fill(~agreed, 0.0)
