import unittest
import torch
from scope_teacher import FIELDS, paired_loss, row_mask, check_totals
from anchor_loss import masked_anchor


class ScopeTest(unittest.TestCase):
    def setUp(self):
        self.c = torch.tensor(
            [
                [0.0, 3.0, 99.0],
                [0.0, 2.0, -1.0],
                [0.0, 2.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 3.0, 1.0],
            ],
            requires_grad=True,
        )
        self.n = torch.tensor(
            [
                [2.0, 0.0, 99.0],
                [3.0, 1.0, 0.0],
                [0.0, 0.0, 2.0],
                [2.0, 0.0, 1.0],
                [0.0, 0.0, 2.0],
            ],
            requires_grad=True,
        )
        self.legal = torch.tensor(
            [[1, 1, 0], [1, 1, 1], [1, 1, 1], [1, 1, 1], [1, 0, 0]], dtype=torch.bool
        )
        self.y = torch.tensor([1, 1, 2, 0, 0])
        self.student = torch.zeros_like(self.n, requires_grad=True)

    def calc(self, rows):
        return paired_loss(
            self.student, self.c, self.n, self.legal, self.legal, self.y, rows
        )

    def test_all_dense_and_other_recover_original_losses(self):
        for flag, t in [(True, self.c), (False, self.n)]:
            loss, keep, _ = self.calc(torch.full((5,), flag, dtype=torch.bool))
            old, accept = masked_anchor(self.student, t, self.legal, self.y)
            self.assertTrue(torch.equal(loss, old) and torch.equal(keep, accept))

    def test_match_slots_after_some_trajectories_end(self):
        rows = row_mask(
            [False, True, False, True, True, False, True, False], [1, 2, 4, 5, 7], "cpu"
        )
        loss, keep, counts = self.calc(rows)
        self.assertEqual(keep.tolist(), [True, False, False, True, False])
        totals = dict(
            zip(FIELDS, counts.tolist(), strict=True),
            states=5,
            anchor_accepted=int(keep.sum()),
        )
        self.assertTrue(check_totals(totals))
        self.assertEqual(totals["clean_disagree"], 4)
        self.assertFalse(check_totals(dict(totals, anchor_accepted=3)))
        loss.sum().backward()
        self.assertIsNone(self.c.grad)
        self.assertIsNone(self.n.grad)
        self.assertTrue(torch.isfinite(self.student.grad).all())
        self.assertTrue(
            (self.student.grad[~keep] == 0).all()
            and (self.student.grad[~self.legal] == 0).all()
        )

    def test_reject_mismatch(self):
        with self.assertRaises(ValueError):
            self.calc(torch.ones(3, dtype=torch.bool))
        for slots in ([-1], [2], [1, 1]):
            with self.assertRaises(ValueError):
                row_mask([0, 1], slots, "cpu")
