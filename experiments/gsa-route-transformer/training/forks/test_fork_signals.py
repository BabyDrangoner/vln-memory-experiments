"""CPU-only tests of hard-negative exclusion, gradients and STOP correction."""

import math
import unittest
from types import SimpleNamespace

import torch

from fork_signals import negatives, ranking, rescue


class SignalTests(unittest.TestCase):
    def setUp(self):
        self.state = SimpleNamespace(
            scan="s", v="x", acts=[None, "gold", "tie", "better", "near", "hard", "far"]
        )
        self.dist = {
            "s": {
                "x": {
                    "goal": 5.0,
                    "gold": 2.0,
                    "tie": 2.9,
                    "better": 1.0,
                    "near": 7.0,
                    "hard": 4.0,
                    "far": 3.0,
                },
                "gold": {"goal": 4.0},
                "tie": {"goal": 4.0},
                "better": {"goal": 4.0},
                "near": {"goal": 2.999},
                "hard": {"goal": 3.0},
                "far": {"goal": 5.0},
            }
        }

    def test_current_label_and_cost_boundaries(self):
        rows = negatives([self.state] * 3, [1, 5, 0], ["goal"] * 3, self.dist)
        self.assertEqual(rows, [[5, 6], [6], []])
        with self.assertRaises(ValueError):
            negatives([self.state], [1], [], self.dist)

    def test_only_top_allowed_action_and_gold_receive_gradients(self):
        x = torch.tensor([[99.0, 2.0, 8.0, 3.0, 1.0, -math.inf]], requires_grad=True)
        loss = ranking(x, torch.tensor([1]), [[3, 4, 5]])
        self.assertEqual(loss.shape, (1,))
        self.assertAlmostEqual(loss.item(), math.log1p(math.exp(1.5)), places=6)
        loss.sum().backward()
        g = 1 / (1 + math.exp(-1.5))
        torch.testing.assert_close(x.grad, torch.tensor([[0.0, -g, 0.0, g, 0.0, 0.0]]))

    def test_empty_and_masked_rows_are_finite_with_zero_gradient(self):
        x = torch.tensor(
            [[1.0, -math.inf], [2.0, -math.inf], [0.0, 1.0]],
            dtype=torch.bfloat16,
            requires_grad=True,
        )
        labels = torch.tensor([0, 0, 1])
        for allowed in ([[], [], []], [[], [1], []]):
            loss = ranking(x, labels, allowed)
            torch.testing.assert_close(loss, torch.zeros(3))
            loss.sum().backward()
            torch.testing.assert_close(x.grad, torch.zeros_like(x))
            x.grad = None

    def test_mixed_rows(self):
        x = torch.tensor([[0.0, 1.0, -math.inf], [1.0, 2.0, 3.0]], requires_grad=True)
        y = ranking(x, torch.tensor([1, 2]), [[], [1]])
        self.assertEqual(y[0].item(), 0.0)
        self.assertAlmostEqual(y[1].item(), math.log1p(math.exp(-0.5)), places=6)
        y.sum().backward()
        torch.testing.assert_close(x.grad[0], torch.zeros(3))
        self.assertTrue(torch.isfinite(x.grad).all())

    def test_rescue_only_first_premature_stop(self):
        def call(action=0, label=5, already=False):
            return rescue(self.state, action, label, "goal", self.dist, already)

        self.assertEqual(call(), (5, True))
        self.assertEqual(call(already=True), (0, False))
        self.assertEqual(call(label=0), (0, False))
        self.assertEqual(call(action=2), (2, False))
        self.dist["s"]["x"]["goal"] = 3.0
        self.assertEqual(call(), (5, True))
        self.dist["s"]["x"]["goal"] = 2.999
        self.assertEqual(call(), (0, False))


if __name__ == "__main__":
    unittest.main()
