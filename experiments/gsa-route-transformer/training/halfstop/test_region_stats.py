import unittest
import torch
from region_stats import FIELDS, region_stats


class RegionTest(unittest.TestCase):
    def test_compared_same_states(self):
        student = torch.tensor(
            [
                [1.0, 0.0, 99.0],
                [1.0, 0.0, -1.0],
                [0.0, -1.0, 1.0],
                [1.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
            ],
            requires_grad=True,
        )
        reference = torch.tensor(
            [
                [0.0, 1.0, 99.0],
                [0.0, 1.0, -1.0],
                [0.0, -1.0, 1.0],
                [1.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
            ],
            requires_grad=True,
        )
        valid = torch.tensor(
            [[1, 1, 0], [1, 1, 1], [1, 1, 1], [1, 1, 1], [1, 0, 0]], dtype=torch.bool
        )
        vals = region_stats(
            student, reference, valid, torch.tensor([1, 2, 2, 0, 0]), [0, -1, -1, 1, 0]
        )
        self.assertFalse(vals.requires_grad)
        d = dict(zip(FIELDS, vals.tolist(), strict=True))
        self.assertEqual(d["far_rows"], 2)
        for k in ("near", "far"):
            self.assertEqual(d[k + "_student_first"], 1)
            self.assertEqual(d[k + "_teacher_first"], 0)
        self.assertAlmostEqual(
            d["far_student_stop_sum"] - d["far_teacher_stop_sum"], d["far_gap_sum"], 6
        )
