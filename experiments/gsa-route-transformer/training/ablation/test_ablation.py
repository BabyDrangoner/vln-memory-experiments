"""Offline tests. Add the directory containing pipeline.py to PYTHONPATH."""

import unittest

from audit_ablation import compare
from study import select
from train_arms import ARMS, FIRST, LATER


def row(arm, sr, spl, step=FIRST):
    return dict(arm=arm, split="dev", n=2890, seed=627, step=step, sr=sr, spl=spl)


class SelectionTests(unittest.TestCase):
    def setUp(self):
        self.rows = [row(arm, 75, 71) for arm in ARMS]

    def test_extend_ties_and_control(self):
        self.rows[0]["sr"] = 90
        self.assertEqual(select(self.rows, True)["arm"], "kd")
        self.rows[2].update(sr=76, spl=70)
        self.assertEqual(select(self.rows, True)["arm"], "memory")
        self.rows.extend(row("memory", 77, 70, step) for step in LATER)
        self.assertEqual(select(self.rows, False)["arm"], "control")
        self.rows[0].update(sr=77, spl=70)
        self.assertEqual(select(self.rows, False)["step"], FIRST)
        self.rows[0]["sr"] = 75
        self.assertEqual(select(self.rows, False)["step"], LATER[0])

    def test_incomplete_panel_or_leakage(self):
        for change in (
            dict(n=192),
            dict(seed=628),
            dict(split="Test_Residential_Basic"),
            dict(step=1536),
            dict(arm="kd"),
        ):
            with self.subTest(change=change):
                rows = [dict(r) for r in self.rows]
                rows[-1].update(change)
                with self.assertRaises(ValueError):
                    select(rows, True)
        with self.assertRaises(ValueError):
            select(self.rows, False)

    def test_pairing_gains_and_losses(self):
        x = {("a", 1, "x"): dict(sr=1, spl=0.9), ("b", 3, "y"): dict(sr=0, spl=0.0)}
        y = {("a", 1, "x"): dict(sr=0, spl=0.0), ("b", 3, "y"): dict(sr=1, spl=0.7)}
        paired = compare(x, y)
        self.assertAlmostEqual(paired["overall"]["spl_pp"], -10)
        self.assertEqual(paired["overall"]["sr_pp"], 0)
        self.assertEqual(paired["scenes"]["a"]["lost"], 1)
        self.assertEqual(paired["scenes"]["b"]["recovered"], 1)
        with self.assertRaises(ValueError):
            compare(x, dict(reversed(y.items())))


if __name__ == "__main__":
    unittest.main()
