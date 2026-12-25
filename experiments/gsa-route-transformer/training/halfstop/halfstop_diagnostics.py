"""Summarize train_fit STOP supervision and fixed train_dev endpoint outcomes separately."""

from collections import Counter
import math
from region_stats import FIELDS,verify_counts

STAT_NAMES = (
    "near_rows",
    "near_teacher_stop_sum",
    "near_student_stop_sum",
    "near_teacher_high",
    "near_gap_sum",
    "near_ce_delta",
    "near_target_sum", *FIELDS,
)


def stats_dict(values):
    stats = dict(zip(STAT_NAMES, values, strict=True))
    for name in ("near_rows", "near_teacher_high"):
        if int(stats[name]) != stats[name]:
            raise ValueError("fractional row count")
        stats[name] = int(stats[name])
    return stats


def check_totals(stats):
    n = stats["near_rows"]
    return (
        verify_counts(stats) and all(math.isfinite(stats[k]) for k in STAT_NAMES)
        and 0 < n <= stats["states"] - stats["negative_stop"] - stats["positive_stop"]
        and 0 <= stats["near_teacher_high"] <= n
        and 0 < stats["near_teacher_stop_sum"] <= n
        and 0 <= stats["near_student_stop_sum"] <= n
        and 0 <= stats["near_gap_sum"] <= n
        and abs(stats["near_teacher_stop_sum"] - stats["near_student_stop_sum"])
        <= stats["near_gap_sum"] + 1e-3
    )


def category(record):
    if record["success"]:
        return "success"
    if record["failed_after_exact_goal"]:
        return "queried_exact"
    if record["failed_after_near"]:
        return "queried_near_only"
    if record["failed_never_near"]:
        return "missed"
    raise ValueError("unclassified failure")


def transitions(old, new, keys):
    result = Counter()
    same = Counter()
    for k in keys:
        seq, a = old[k]
        other, b = new[k]
        label = category(a) + "_to_" + category(b)
        result[label] += 1
        if seq == other:
            same[label] += 1
    if sum(result.values()) != len(keys) or any(
        value > result[k] for k, value in same.items()
    ):
        raise ValueError("population")
    return dict(n=len(keys), pairs=dict(result), same_queries=dict(same))
