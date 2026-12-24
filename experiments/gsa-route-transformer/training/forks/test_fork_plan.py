"""Test selection boundaries without any GPU, training data or test access."""

import unittest

from fork_plan import BASE, FIRST, PRIMARY, SECOND, choose, policy


def report(arm, sr=77.0, spl=74.0, step=FIRST):
    return dict(
        arm=arm, step=step, split="dev", seed=627, n=2890, batch=4, sr=sr, spl=spl
    )


class Rules(unittest.TestCase):
    def setUp(self):
        self.prev = dict(report("combined", step=1536), sha256=BASE)
        self.rows = [report(k) for k in PRIMARY]
        self.pending = {(arm, FIRST) for arm in PRIMARY}

    def test_threshold(self):
        self.assertIsNone(choose(self.rows, self.pending, self.prev))
        self.rows[-1].update(sr=76.99, spl=79.0)
        self.assertIsNone(choose(self.rows, self.pending, self.prev))
        self.rows[1].update(sr=77.5, spl=73.6)
        self.assertEqual(choose(self.rows, self.pending, self.prev)["arm"], "dense")

    def test_duplicate_or_wrong_panel(self):
        for error in (
            dict(split="Test_Residential_Basic"),
            dict(n=192),
            dict(seed=628),
            dict(batch=8),
            dict(arm="ranking"),
            dict(step=15),
        ):
            with self.subTest(error=error), self.assertRaises(ValueError):
                choose(self.rows[:-1] + [dict(self.rows[-1], **error)], self.pending)
        with self.assertRaises(ValueError):
            choose(self.rows[:-1], self.pending)
        with self.assertRaises(ValueError):
            choose(self.rows, self.pending, dict(self.prev, sha256="other"))

    def test_tie_breaks(self):
        self.assertEqual(choose(self.rows, self.pending)["arm"], "control")
        self.rows[3].update(sr=78.0, spl=73.0)
        self.assertEqual(choose(self.rows, self.pending)["arm"], "rescue")
        self.assertEqual(
            choose(
                self.rows + [report("joint", 78.0, 73.0, 1024)],
                self.pending | {("joint", 1024)},
            )["step"],
            FIRST,
        )

    def test_second_round_inherits_best(self):
        for base in PRIMARY:
            primary = policy(base, base)
            for arm in SECOND:
                p = policy(arm, base)
                for k in ("dense", "ranking", "rescue"):
                    self.assertEqual(p[k], primary[k])
                self.assertEqual(p["tour"], arm in ("tour", "refresh"))
                self.assertEqual(p["anneal"], arm in ("anneal", "refresh"))
        with self.assertRaises(ValueError):
            policy("control", "dense")


if __name__ == "__main__":
    unittest.main()
