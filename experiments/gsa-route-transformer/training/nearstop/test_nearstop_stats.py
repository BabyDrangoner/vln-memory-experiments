import unittest
from nearstop_diagnostics import stats_dict, check_totals, transitions


class StatsTest(unittest.TestCase):
    def test_counters(self):
        totals = dict(
            stats_dict([3.0, 1.1, 1.4, 1.0, 0.5, -0.2]),
            positive_stop=4,
            negative_stop=11,
            states=18,
        )
        self.assertTrue(check_totals(totals))
        for override in (
            dict(near_rows=4),
            dict(near_teacher_high=5),
            dict(near_ce_delta=float("nan")),
            dict(near_gap_sum=0.1),
        ):
            self.assertFalse(check_totals(dict(totals, **override)))

    def test_endpoint_pairs(self):
        def obs(same, goal=0, near=0, ok=0):
            return (0, same), dict(
                success=ok,
                failed_after_exact_goal=goal,
                failed_after_near=near,
                failed_never_near=int(not (near or ok)),
            )

        before = [obs(1, ok=1), obs(0, near=1), obs(0), obs(2, goal=1, near=1)]
        after = [obs(1, near=1), obs(0, ok=1), obs(1, ok=1), obs(1, near=1)]
        counts = transitions(before, after, list(range(4)))
        self.assertEqual(
            counts["same_queries"],
            dict(success_to_queried_near_only=1, queried_near_only_to_success=1),
        )
        self.assertEqual(counts["pairs"]["missed_to_success"], 1)
        self.assertEqual(counts["pairs"]["queried_exact_to_queried_near_only"], 1)
