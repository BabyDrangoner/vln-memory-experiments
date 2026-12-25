import math
import unittest
import torch
from stoprank_loss import EpisodeRank


class TestStopRank(unittest.TestCase):
    def test_hardest_by_slot(self):
        a = torch.tensor(
            [
                [1.0, 0.0, -torch.inf],
                [12.0, 0.0, -torch.inf],
                [0.0, 0.0, 0.0],
                [3.0, -torch.inf, -torch.inf],
            ],
            requires_grad=True,
        )
        b = torch.tensor([[1.0, 1.0], [0.0, 0.0]], requires_grad=True)
        c = torch.tensor([[1.0, 0.0]], requires_grad=True)
        calc = EpisodeRank(0.2)
        calc.add(a, [0, 2, 6, 7], [-1, -1, -1, 0])
        calc.add(b, [0, 6], [1, -1])
        calc.add(c, [6], [1])
        loss, n, m = calc.finish(c)
        self.assertEqual((n, m), (2, 1))
        self.assertAlmostEqual(
            float(loss.detach()),
            (0.2 * math.log1p(math.exp(1.5)) + math.log1p(math.exp(-0.5))) / 4,
            6,
        )
        loss.backward()
        self.assertTrue(torch.isfinite(a.grad).all())
        self.assertEqual(float(a.grad[1:].abs().sum()), 0)
        self.assertGreater(float(a.grad[0, 0]), 0)
        self.assertGreater(float(b.grad[1, 0]), 0)
        self.assertLess(float(b.grad[0, 0]), 0)
        self.assertLess(float(c.grad[0, 0]), 0)

    def test_no_pair(self):
        calc = EpisodeRank(0.2)
        a = torch.tensor(
            [[0.0, -torch.inf], [0.0, 0.0], [0.0, 0.0]], requires_grad=True
        )
        calc.add(a, [1, 2, 3], [0, -1, 1])
        loss, n, m = calc.finish(a)
        loss.backward()
        self.assertEqual(
            (n, m, float(loss.detach()), float(a.grad.abs().sum())), (0, 0, 0.0, 0.0)
        )

    def test_competing_moves_use_probability(self):
        calc = EpisodeRank(0.2)
        a = torch.tensor([[0.0, 0.0, 0.0], [0.0, 0.0, -torch.inf]], requires_grad=True)
        calc.add(a[:1], [4], [-1])
        calc.add(a[1:], [4], [1])
        loss, n, m = calc.finish(a)
        self.assertEqual((n, m), (1, 0))
        self.assertAlmostEqual(
            float(loss.detach()), math.log1p(math.exp(0.5) / 2) / 4, 6
        )
        with self.assertRaises(ValueError):
            calc.add(a[:1], [4], [-1])
