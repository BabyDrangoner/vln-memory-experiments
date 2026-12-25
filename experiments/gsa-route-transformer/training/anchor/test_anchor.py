import torch
import unittest
from anchor_loss import masked_anchor, frozen_parent


class Anchor(unittest.TestCase):
    def test_safe_mask(self):
        z = torch.tensor(
            [
                [1.0, 3.0, -torch.inf],
                [1.0, 2.0, 3.0],
                [9.0, -torch.inf, -torch.inf],
                [2.0, 1.0, 0.0],
            ],
            requires_grad=True,
        )
        t = torch.tensor(
            [[2.0, 1.0, 90.0], [2.0, 0.0, 3.0], [9.0, 7.0, 1.0], [0.0, 1.0, 2.0]],
            requires_grad=True,
        )
        y = torch.tensor([0, 1, 0, 2])
        mask = torch.isfinite(z)
        kl, keep = masked_anchor(z, t, mask, y)
        self.assertEqual(keep.tolist(), [True, False, False, True])
        self.assertTrue(kl.isfinite().all())
        self.assertEqual(kl[1:3].sum().item(), 0)
        self.assertGreater(kl[0].item(), 0.0)
        kl.sum().backward()
        self.assertIsNone(t.grad)
        self.assertTrue(z.grad.isfinite().all())
        self.assertEqual(z.grad[0].sign().tolist(), [-1, 1, 0])
        self.assertEqual(z.grad[1:3].abs().sum().item(), 0)
        self.assertLess(z.grad[3, 2].item(), 0.0)

    def test_frozen(self):
        student = torch.nn.Linear(3, 4)
        rng = torch.get_rng_state()
        parent = frozen_parent(student)
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        self.assertFalse(parent.training)
        self.assertFalse(parent.weight.requires_grad)
        v = torch.ones((4, 3))
        s = student(v)
        kl, accepted = masked_anchor(s, parent(v), torch.isfinite(s), s.argmax(1))
        self.assertTrue(accepted.all())
        self.assertEqual(kl.sum().item(), 0)
        saved = parent(v)
        with torch.no_grad():
            student.weight[0].add_(4.0)
        self.assertTrue(torch.equal(parent(v), saved))
        self.assertFalse(torch.equal(parent(v), student(v)))
