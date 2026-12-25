"""Read-only parent/student comparisons along student rollouts."""

import torch

FIELDS = (
    "near_student_first",
    "near_teacher_first",
    "far_student_first",
    "far_teacher_first",
    "far_teacher_stop_sum",
    "far_student_stop_sum",
    "far_gap_sum",
    "far_rows",
)


@torch.no_grad()
def region_stats(student, reference, valid, labels, roles):
    r = torch.as_tensor(roles, dtype=torch.int8, device=student.device)
    near = (r == 0) & (labels != 0)
    far = (r == -1) & (labels != 0)

    def stop(logits):
        panel = logits.float().masked_fill(~valid, -torch.inf)
        return panel.softmax(1)[:, 0], panel.argmax(1) == 0

    p, s = stop(student)
    q, t = stop(reference)
    return torch.stack(
        (
            (s & near).sum(),
            (t & near).sum(),
            (s & far).sum(),
            (t & far).sum(),
            (q * far).sum(),
            (p * far).sum(),
            ((p - q).abs() * far).sum(),
            far.sum(),
        )
    )


def verify_counts(d):
    n = d["negative_stop"]
    return (
        d["far_rows"] == n
        and 0 < n
        and all(
            0 <= d[f"far_{name}"] <= n
            for name in (
                "student_first",
                "teacher_first",
                "teacher_stop_sum",
                "student_stop_sum",
                "gap_sum",
            )
        )
        and 0 <= d["near_student_first"] <= d["near_rows"]
        and 0 <= d["near_teacher_first"] <= d["near_rows"]
        and abs(d["far_teacher_stop_sum"] - d["far_student_stop_sum"])
        <= d["far_gap_sum"] + 1e-3
        and abs(d["near_target_sum"] - 0.5 * d["near_teacher_stop_sum"]) < 1e-4
    )
