"""CPU checks of the half-strength near-goal STOP target."""

import sys
import unittest
from pathlib import Path

import torch
import torch.nn.functional as F

from halfstop_loss import near_ce

# A deployed experiment keeps the two losses in one code directory.
# In the source tree, the full-strength reference lives in a sibling.
try:
    from nearstop_loss import near_ce as full_near_ce
except ModuleNotFoundError as exc:
    if exc.name != "nearstop_loss":
        raise
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "nearstop"))
    try:
        from nearstop_loss import near_ce as full_near_ce
    finally:
        sys.path.pop(0)


class HalfStopTests(unittest.TestCase):
    def test_midpoint_and_statistics(self):
        # Two near moves, a distant move, an exact endpoint and forced STOP.
        z = torch.tensor(
            [
                [0.0, 3.0, 1.0, -torch.inf],
                [2.0, 88.0, 0.0, 77.0],
                [0.0, 1.0, 2.0, 3.0],
                [1.0, 2.0, -torch.inf, -torch.inf],
                [1.0, -torch.inf, -torch.inf, -torch.inf],
            ],
            requires_grad=True,
        )
        teacher = torch.tensor(
            [
                [0.0, 0.0, 0.0, 99.0],
                [0.0, 99.0, 0.0, 98.0],
                [2.0, 1.0, 0.0, 3.0],
                [2.0, 1.0, 99.0, 99.0],
                [0.0, 99.0, 99.0, 99.0],
            ],
            requires_grad=True,
        )
        valid = torch.tensor(
            [[1, 1, 1, 0], [1, 0, 1, 0], [1, 1, 1, 1], [1, 1, 0, 0], [1, 0, 0, 0]],
            dtype=torch.bool,
        )
        labels = torch.tensor([1, 2, 2, 0, 0])
        roles = [0, 0, -1, 1, 0]
        masked = z.masked_fill(~valid, -torch.inf)
        base = F.cross_entropy(masked, labels, reduction="none")
        full, _ = full_near_ce(z, teacher.detach(), valid, labels, roles)
        half, stats = near_ce(z, teacher, valid, labels, roles)

        torch.testing.assert_close(half, (full + base) * 0.5)
        torch.testing.assert_close(half[2:], base[2:], rtol=0, atol=0)
        self.assertEqual(half[-1].item(), 0.0)
        self.assertTrue(half.isfinite().all())
        self.assertEqual(stats.shape, (7,))
        self.assertFalse(stats.requires_grad)
        self.assertTrue(stats.is_floating_point())
        q = torch.tensor([1 / 3, 0.5])
        p = masked.detach()[:2].softmax(1)[:, 0]
        expected = torch.tensor(
            [
                2.0,
                q.sum(),
                p.sum(),
                1.0,
                (p - q).abs().sum(),
                (half.detach() - base.detach()).sum(),
                0.5 * q.sum(),
            ]
        )
        torch.testing.assert_close(stats, expected)
        g0 = torch.autograd.grad(base.sum(), z)[0]
        g1 = torch.autograd.grad(full.sum(), z)[0]
        half.sum().backward()
        self.assertIsNone(teacher.grad)
        self.assertTrue(z.grad.isfinite().all())
        torch.testing.assert_close(z.grad, 0.5 * (g0 + g1))
        torch.testing.assert_close(z.grad[:2, 0], p - 0.5 * q)
        torch.testing.assert_close(z.grad[2:], g0[2:], rtol=0, atol=0)
        self.assertEqual(z.grad[~valid].abs().sum().item(), 0.0)

    def test_no_near_moves(self):
        for scores, labels, roles in (
            ([[1.0], [0.0]], [0, 0], [0, 0]),
            ([[0.0, 1.0], [2.0, 3.0]], [1, 0], [-1, 1]),
            ([[2.0, -torch.inf], [0.0, 2.0]], [0, 1], [0, -1]),
        ):
            z = torch.tensor(scores, requires_grad=True)
            teacher = z.detach().clone().requires_grad_(True)
            y = torch.tensor(labels)
            base = F.cross_entropy(z, y, reduction="none")
            expected_grad = torch.autograd.grad(base.sum(), z)[0]
            half, stats = near_ce(z, teacher, torch.isfinite(z), y, roles)
            torch.testing.assert_close(half, base, rtol=0, atol=0)
            torch.testing.assert_close(stats, torch.zeros(7))
            half.sum().backward()
            self.assertIsNone(teacher.grad)
            self.assertTrue(z.grad.isfinite().all())
            torch.testing.assert_close(z.grad, expected_grad, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
