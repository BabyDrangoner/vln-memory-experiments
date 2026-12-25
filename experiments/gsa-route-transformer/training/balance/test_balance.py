import unittest
import torch
from arrival_loss import terminal_margin
from stop_balance import reweighted


class Reweight(unittest.TestCase):
    def test_goal_only(self):
        z = torch.tensor([[0.0, 1.0], [1.0, 0.0], [2.0, 3.0]], requires_grad=True)
        y = torch.tensor([0, 1, 0])
        out = reweighted(z, y, [1, -1, 0], 0.0)
        out.sum().backward()
        self.assertEqual(z.grad.sign().tolist(), [[-1, 1], [0, 0], [0, 0]])
        self.assertGreater(out[0].item(), 0.0)

    def test_scaled(self):
        z = torch.tensor(
            [[2.0, 1.0, -torch.inf], [0.0, 2.0, 1.0], [1.0, -torch.inf, -torch.inf]],
            requires_grad=True,
        )
        y = torch.tensor([0, 1, 0])
        out = reweighted(z, y, [1, -1, 0], 1 / 7)
        ref = terminal_margin(z, y, [1, -1, 0])
        torch.testing.assert_close(out, ref * torch.tensor([1.0, 1 / 7, 0.0]))
        out.sum().backward()
        self.assertTrue(torch.isfinite(z.grad).all())
        with self.assertRaises(ValueError):
            reweighted(z, y, [1, -1, 0], 1.0)
