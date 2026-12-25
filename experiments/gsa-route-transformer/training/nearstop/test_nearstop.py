"""Synthetic CPU checks of the training-only near-goal loss."""

import math
import unittest

import torch
import torch.nn.functional as F

from nearstop_loss import near_ce


class NearStopTest(unittest.TestCase):
    def test_mixed_batch(self):
        # Two near-goal moves, a distant move, exact goal and forced STOP.
        z = torch.tensor(
            [
                [0.0, 1.0, 2.0, -torch.inf],
                [2.0, 0.0, 99.0, 88.0],
                [0.0, 1.0, 2.0, 3.0],
                [1.0, 2.0, -torch.inf, -torch.inf],
                [0.0, -torch.inf, -torch.inf, -torch.inf],
            ],
            requires_grad=True,
        )
        t = torch.tensor(
            [
                [0.0, 0.0, 0.0, 99.0],
                [0.0, 0.0, 98.0, 97.0],
                [9.0, 1.0, 2.0, 3.0],
                [2.0, 1.0, 90.0, 91.0],
                [1.0, 99.0, 99.0, 99.0],
            ],
            requires_grad=True,
        )
        valid = torch.tensor(
            [[1, 1, 1, 0], [1, 1, 0, 0], [1, 1, 1, 1], [1, 1, 0, 0], [1, 0, 0, 0]],
            dtype=torch.bool,
        )
        labels = torch.tensor([2, 1, 1, 0, 0])
        loss, stats = near_ce(z, t, valid, labels, [0, 0, -1, 1, 0])
        base = F.cross_entropy(
            z.masked_fill(~valid, -torch.inf), labels, reduction="none"
        )
        # Equivalent identity CE_new - CE_old = -q * log odds(STOP).
        odds = torch.tensor([-math.log(math.e + math.exp(2)), 2.0])
        q = torch.tensor([1 / 3, 0.5])
        p = odds.sigmoid()
        delta = -q * odds
        torch.testing.assert_close(loss[:2], base[:2] + delta)
        torch.testing.assert_close(loss[2:], base[2:], rtol=0, atol=0)
        self.assertEqual(loss[-1].item(), 0.0)
        self.assertFalse(stats.requires_grad)
        self.assertTrue(stats.is_floating_point())
        torch.testing.assert_close(
            stats,
            torch.tensor([2, q.sum(), p.sum(), 1, (p - q).abs().sum(), delta.sum()]),
        )
        expected_grad = torch.autograd.grad(base[2:].sum(), z)[0]
        loss.sum().backward()
        self.assertIsNone(t.grad)
        self.assertTrue(torch.isfinite(z.grad).all())
        self.assertEqual(z.grad[~valid].abs().sum().item(), 0.0)
        torch.testing.assert_close(z.grad[:2, 0], p - q)
        torch.testing.assert_close(z.grad[2:], expected_grad[2:])

    def test_parent_match_keeps_conditional_move_learning(self):
        z = torch.tensor([[2.0, 1.0, -1.0]], requires_grad=True)
        t = z.detach().clone().requires_grad_(True)
        loss, stats = near_ce(
            z, t, torch.ones_like(z, dtype=torch.bool), torch.tensor([2]), [0]
        )
        loss.backward()
        self.assertIsNone(t.grad)
        self.assertAlmostEqual(stats[4].item(), 0.0, places=6)
        self.assertAlmostEqual(z.grad[0, 0].item(), 0.0, places=6)
        torch.testing.assert_close(
            z.grad[0, 1:], torch.tensor([1.0, -1.0]) * torch.sigmoid(torch.tensor(2.0))
        )

    def test_no_selected_rows(self):
        for scores, labels, roles in (
            ([[2.0], [0.0]], [0, 0], [0, 0]),
            ([[1.0, 2.0], [4.0, 1.0]], [1, 0], [-1, 1]),
            ([[0.0, -torch.inf], [0.0, 1.0]], [0, 1], [0, -1]),
        ):
            z = torch.tensor(scores, requires_grad=True)
            target = torch.tensor(labels)
            loss, stats = near_ce(z, z.detach(), torch.isfinite(z), target, roles)
            torch.testing.assert_close(
                loss, F.cross_entropy(z, target, reduction="none")
            )
            torch.testing.assert_close(stats, torch.zeros(6))
            loss.sum().backward()
            self.assertTrue(torch.isfinite(z.grad).all())

    def test_low_precision_extreme_logits(self):
        z = torch.tensor(
            [[1000.0, -1000.0, -torch.inf], [-1000.0, 1000.0, -torch.inf]],
            dtype=torch.bfloat16,
            requires_grad=True,
        )
        loss, stats = near_ce(
            z, z.detach().flip(0), torch.isfinite(z), torch.tensor([1, 1]), [0, 0]
        )
        self.assertEqual(loss.dtype, torch.float32)
        torch.testing.assert_close(loss, torch.full((2,), 2000.0))
        self.assertTrue(torch.isfinite(stats).all())
        loss.sum().backward()
        self.assertTrue(torch.isfinite(z.grad).all())

    def test_alignment(self):
        z = torch.tensor([[0.0, 1.0]])
        with self.assertRaises(ValueError):
            near_ce(z, z, torch.isfinite(z), torch.tensor([1]), [])
        with self.assertRaises(ValueError):
            near_ce(z, z, z, torch.tensor([1]), [0])


if __name__ == "__main__":
    unittest.main()
