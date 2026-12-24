"""CPU-only tests with small synthetic states and the released action-head schema."""

import tempfile
import unittest
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from teacher import FrozenActions, kd_loss


class TeacherTests(unittest.TestCase):
    def test_fusion_and_strict_load(self):
        torch.manual_seed(77)
        raw = {"bert.unused": torch.tensor(0)}
        for name, width in (
            ("global_sap_head", 768),
            ("local_sap_head", 768),
            ("sap_fuse_linear", 1536),
        ):
            layers = nn.Sequential(
                nn.Linear(width, 768),
                nn.ReLU(),
                nn.LayerNorm(768, eps=1e-12),
                nn.Linear(768, 1),
            )
            raw.update(layers.state_dict(prefix="bert." + name + ".net."))
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "fixture.pt"
            torch.save(raw, path)
            rng = torch.get_rng_state()
            teacher = FrozenActions(path)
            self.assertTrue(torch.equal(rng, torch.get_rng_state()))
            self.assertEqual(len(teacher.state_dict()), 18)
            self.assertFalse(any(p.requires_grad for p in teacher.parameters()))
            self.assertFalse(teacher.training)

            g = torch.randn(2, 3, 768, requires_grad=True)
            local = torch.randn(2, 5, 768)
            # [STOP, neighbor, remote] versus [STOP, neighbor, pad].
            x = {
                "g": g,
                "l": local,
                "gm": torch.tensor([[1, 1, 1], [1, 1, 0]], dtype=torch.bool),
                "lm": torch.tensor(
                    [[1, 1, 1, 1, 0], [1, 1, 0, 0, 0]], dtype=torch.bool
                ),
                "a": torch.tensor(
                    [
                        [[1, 0, 0, 0, 0], [0, 0, 1, 0, 0], [0, 1, 0, 1, 0]],
                        [[1, 0, 0, 0, 0], [0, 1, 0, 0, 0], [0, 0, 0, 0, 0]],
                    ],
                    dtype=torch.bool,
                ),
            }
            with torch.autocast("cpu", dtype=torch.bfloat16):
                scores = teacher(x)
            self.assertFalse(scores.requires_grad)
            self.assertEqual(scores.dtype, torch.float32)
            gate = teacher.sap_fuse_linear(
                torch.cat([g[:, 0], local[:, 0]], dim=1)
            ).sigmoid()
            expected = teacher.global_sap_head(g).squeeze(-1) * gate
            weights = teacher.local_sap_head(local).squeeze(-1) * (1 - gate)
            expected[:, 0] += weights[:, 0]
            expected[0, 1] += weights[0, 2]
            expected[0, 2] += weights[0, 1] + weights[0, 3]
            expected[1, 1] += weights[1, 1]
            expected[1, 2] = -torch.inf
            torch.testing.assert_close(scores, expected)
            del raw["bert.local_sap_head.net.3.bias"]
            torch.save(raw, path)
            with self.assertRaises(RuntimeError):
                FrozenActions(path)

    def test_kl_mask_gradients_agreement_and_empty_support(self):
        valid = torch.tensor(
            [[1, 1, 0], [1, 1, 1], [1, 0, 0], [0, 0, 0]], dtype=torch.bool
        )
        teacher = torch.tensor(
            [
                [3.0, 1.0, -torch.inf],
                [4.0, 0.0, 3.0],
                [2.0, -torch.inf, -torch.inf],
                [-torch.inf] * 3,
            ],
            requires_grad=True,
        )
        student = torch.tensor(
            [
                [1.0, 5.0, -torch.inf],
                [0.0, 6.0, 3.0],
                [5.0, -torch.inf, -torch.inf],
                [-torch.inf] * 3,
            ],
            requires_grad=True,
        )
        labels = torch.tensor([0, 1, 0, 0])
        t = 2.0
        loss = kd_loss(student, teacher, valid, labels, t)
        ref = (
            F.kl_div(
                F.log_softmax(student[0, :2] / t, -1),
                F.softmax(teacher[0, :2] / t, -1),
                reduction="sum",
            )
            * t
            * t
        )
        torch.testing.assert_close(loss[0], ref)
        self.assertEqual(loss.shape, (4,))
        self.assertTrue(torch.equal(loss[1:], torch.zeros(3)))
        loss.sum().backward()
        self.assertTrue(torch.isfinite(student.grad).all())
        self.assertTrue((student.grad[1:] == 0).all())
        self.assertEqual(student.grad[0, 2].item(), 0.0)
        self.assertLess(student.grad[0, 0].item(), 0.0)
        self.assertGreater(student.grad[0, 1].item(), 0.0)
        self.assertIsNone(teacher.grad)
        with self.assertRaises(ValueError):
            kd_loss(student, teacher, valid, labels, temperature=0.0)


if __name__ == "__main__":
    unittest.main()
