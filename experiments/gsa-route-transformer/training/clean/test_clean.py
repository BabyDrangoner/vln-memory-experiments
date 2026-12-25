import unittest
import torch
from clean_storage import check_free
from clean_teacher import paired_loss


class TeacherTest(unittest.TestCase):
    def test_masks_and_detach(self):
        mask = torch.tensor(
            [[1, 1, 0], [1, 1, 1], [1, 0, 0], [1, 1, 1], [1, 1, 1]], dtype=torch.bool
        )
        student = torch.zeros(5, 3, requires_grad=True)
        teacher = torch.tensor(
            [
                [0.0, 2.0, 100.0],
                [0.0, 0.0, 1.0],
                [0.0, 100.0, 0.0],
                [2.0, 0.0, 0.0],
                [0.0, 0.0, 2.0],
            ],
            requires_grad=True,
        )
        noisy = torch.tensor(
            [
                [2.0, 0.0, 22.0],
                [0.0, 1.0, 0.0],
                [0.0, 9.0, 0.0],
                [2.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
            ],
            requires_grad=True,
        )
        loss, keep, stats = paired_loss(
            student, teacher, noisy, mask, mask, torch.tensor([1, 1, 0, 0, 0])
        )
        self.assertEqual(stats.tolist(), [2, 1, 1, 3, 1, 2])
        self.assertEqual(keep.tolist(), [True, False, False, True, False])
        loss.sum().backward()
        self.assertIsNone(teacher.grad)
        self.assertIsNone(noisy.grad)
        self.assertTrue(torch.isfinite(student.grad).all())
        self.assertTrue(
            (student.grad[~keep] == 0).all() and (student.grad[~mask] == 0).all()
        )
        self.assertLess(float(student.grad[0, 1]), 0)

    def test_different_actions(self):
        scores = torch.ones(1, 2)
        with self.assertRaises(ValueError):
            paired_loss(
                scores, scores, scores, scores.bool(), ~scores.bool(), torch.tensor([0])
            )

    def test_separate_reserves(self):
        base = 1536 * 1024**2 + 365_000_000 + 128 * 1024**2
        check_free(base + 48_000_001, 1)
        for available, n in [(base, 0), (base + 48_000_000, 1), (base * 2, 2)]:
            with self.assertRaises(ValueError):
                check_free(available, n)
