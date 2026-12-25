"""Check training-only worst-step STOP loss with shrinking rollout batches."""

import math
import unittest

import torch

from farstop_loss import FarStop


class FarStopTest(unittest.TestCase):
    def test_slot_isolation_weights_and_peak_gradient(self):
        a = torch.tensor(
            [
                [2.0, 1.0, -torch.inf],
                [0.0, 0.0, 0.0],
                [20.0, 0.0, -torch.inf],
                [8.0, -torch.inf, -torch.inf],
            ],
            requires_grad=True,
        )
        b = torch.tensor([[0.0, 0.0], [1.0, 2.0]], requires_grad=True)
        c = torch.tensor([[11.0, 0.0], [1.0, 2.0]], requires_grad=True)
        calc = FarStop(0.2)
        calc.add(a, [3, 4, 5, 6], [-1, -1, 0, 0])
        calc.add(b, [4, 3], [-1, -1])
        calc.add(c, [3, 7], [1, -1])
        loss, n, high = calc.finish(c)
        self.assertIs(type(n), int)
        self.assertIs(type(high), int)
        self.assertEqual((n, high), (3, 2))
        expected = (
            0.2 * math.log1p(math.e) + math.log(2.0) + math.log1p(1 / math.e)
        ) / 4
        self.assertAlmostEqual(loss.item(), expected, places=6)
        loss.backward()
        for z in (a, b, c):
            self.assertTrue(torch.isfinite(z.grad).all())
        expert = 0.2 / (4 * (1 + math.exp(-1)))
        sampled = 1 / (4 * (1 + math.exp(1)))
        torch.testing.assert_close(a.grad[0], torch.tensor([expert, -expert, 0.0]))
        torch.testing.assert_close(a.grad[1:], torch.zeros_like(a.grad[1:]))
        torch.testing.assert_close(b.grad, torch.tensor([[0.125, -0.125], [0.0, 0.0]]))
        torch.testing.assert_close(
            c.grad, torch.tensor([[0.0, 0.0], [sampled, -sampled]])
        )

    def test_peak_uses_stop_probability_and_all_moves(self):
        # The highest raw STOP logit is in row 0. Row 1 has the higher odds.
        x = torch.tensor([[9.0, 10.0, -torch.inf], [0.0, 0.0, 0.0]], requires_grad=True)
        calc = FarStop(0.2)
        calc.add(x[:1], [5], [-1])
        calc.add(x[1:], [5], [-1])
        loss, n, high = calc.finish(x)
        self.assertEqual((n, high), (1, 0))
        self.assertAlmostEqual(loss.item(), math.log1p(0.5) / 4, places=6)
        loss.backward()
        torch.testing.assert_close(
            x.grad, torch.tensor([[0.0, 0.0, 0.0], [1 / 12, -1 / 24, -1 / 24]])
        )

    def test_empty_forced_and_masked(self):
        for values, roles in (
            ([], []),
            ([[0.0], [8.0]], [0, 0]),
            ([[0.0, -torch.inf], [12.0, 1.0], [1.0, 0.0]], [0, 1, 0]),
            ([[0.0, -torch.inf]], [-1]),
        ):
            x = (
                torch.tensor(values)
                .reshape(len(values), len(values[0]) if values else 1)
                .requires_grad_()
            )
            calc = FarStop(0.2)
            calc.add(x, list(range(len(roles))), roles)
            loss, n, high = calc.finish(x)
            self.assertEqual((loss.item(), n, high), (0.0, 0, 0))
            loss.backward()
            torch.testing.assert_close(x.grad, torch.zeros_like(x))

    def test_tied_steps_and_padding(self):
        x = torch.tensor(
            [[0.0, 0.0, -torch.inf], [0.0, 0.0, -torch.inf]], requires_grad=True
        )
        calc = FarStop(0.2)
        calc.add(x[:1], [4], [-1])
        calc.add(x[1:], [4], [-1])
        loss, n, high = calc.finish(x)
        self.assertEqual((n, high), (1, 1))
        loss.backward()
        torch.testing.assert_close(
            x.grad, torch.tensor([[0.125, -0.125, 0.0], [0.0, 0.0, 0.0]])
        )

    def test_bad_alignment(self):
        calc = FarStop(0.2)
        x = torch.zeros(2, 3)
        for slots, roles in (
            ([2, 2], [-1, -1]),
            ([0], [-1]),
            ([0, 5], [1]),
            ([1, 4], [-1, 2]),
        ):
            with self.assertRaises(ValueError):
                calc.add(x, slots, roles)


if __name__ == "__main__":
    unittest.main()
