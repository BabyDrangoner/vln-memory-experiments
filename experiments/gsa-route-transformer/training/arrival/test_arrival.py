import unittest
from types import SimpleNamespace
import torch
from arrival_loss import stop_roles, terminal_margin


class Arrival(unittest.TestCase):
    def test_sides(self):
        states = [SimpleNamespace(scan="x", v=k, acts=[None, 1, 2]) for k in range(4)]
        states[3].acts = [None]
        distance = {"x": {i: {0: i * 1.5} for i in range(4)}}
        self.assertEqual(
            stop_roles(states, [0, 1, 2, 0], [0] * 4, distance), [1, 0, -1, 0]
        )
        self.assertEqual(
            stop_roles(states, [0, 0, 0, 0], [0] * 4, distance), [1, 0, 0, 0]
        )

    def test_gradient(self):
        m = -torch.inf
        z = torch.tensor(
            [[1.0, 3.0, 2.0, m], [2.0, 0.0, 4.0, m], [2.0, 1.0, m, m], [1.0, m, m, m]],
            requires_grad=True,
        )
        v = terminal_margin(z, torch.tensor([0, 1, 1, 0]), [1, -1, 0, 0])
        self.assertTrue(v.isfinite().all())
        self.assertEqual(v[2:].sum().item(), 0.0)
        v.sum().backward()
        self.assertEqual(
            z.grad.sign().tolist(),
            [[-1, 1, 0, 0], [1, -1, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]],
        )

    def test_all_forced(self):
        z = torch.ones((2, 1), requires_grad=True)
        terminal_margin(z, torch.zeros(2, dtype=torch.long), [0, 0]).sum().backward()
        self.assertEqual(z.grad.sum().item(), 0)
