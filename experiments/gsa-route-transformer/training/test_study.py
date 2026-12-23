"""Offline checks of panel separation, thresholds, and model-selection policy."""

import hashlib
import json
import unittest
from pathlib import Path

from pipeline import CANDIDATES, SIZES, VAL, TEST, macro

P = Path(__file__).resolve().parents[3]
REPORT = P / "results/20261224-gsa-route-transformer"


class StudyTests(unittest.TestCase):
    def setUp(self):
        self.ref = json.loads((REPORT / "paper.json").read_bytes())["memoir"]
        self.base = {s: dict(sr=self.ref[s][0], spl=self.ref[s][1]) for s in TEST}

    def test_equal_groups(self):
        same = macro([self.base], self.ref)
        self.assertAlmostEqual(same["macro8"]["memoir_sr"], 63.525)
        self.assertAlmostEqual(same["macro8"]["memoir_spl"], 58.5125)
        self.assertFalse(same["macro8"]["above_both"])
        self.assertFalse(same["all_orders_finished"])
        self.assertEqual(sum(SIZES[k] for k in VAL + TEST), 116400)
        self.assertEqual(CANDIDATES, [2000, 8000, 16000, 28000, 40000])

    def test_not_above_each_group(self):
        better = {
            s: dict(sr=r["sr"] + 1, spl=r["spl"] + 1) for s, r in self.base.items()
        }
        better[TEST[0]]["sr"] -= 2
        m = macro([self.base, better, better], self.ref)
        self.assertTrue(m["macro8"]["above_both"])
        self.assertFalse(m["above_all_four"])
        self.assertFalse(m["above_all_eight"])
        self.assertTrue(m["all_orders_finished"])
        del better[TEST[-1]]
        with self.assertRaises(KeyError):
            macro([better], self.ref)

    def test_roster(self):
        raw = (P / "experiments/route-transformer/src/roster.json").read_bytes()
        self.assertEqual(
            hashlib.sha256(raw).hexdigest(),
            "9e196f2f993188d4078a51c48580bf4e23d4ef2db88b6cde0ba46510d246ae7d",
        )
        data = json.loads(raw)["panels"]
        self.assertEqual(len(set(data["train_fit"])), 49)
        self.assertEqual(len(set(data["confirm"] + data["discovery"])), 12)
        self.assertEqual(
            len(set(data["train_fit"] + data["confirm"] + data["discovery"])), 61
        )

    def test_published_source(self):
        cfg = json.loads((REPORT / "config.json").read_bytes())
        root = P / "experiments"
        for k, path in {
            "model.py": root / "route-transformer/src/model.py",
            "gr.py": root / "gsa-route-transformer/src/gr.py",
            "batch.py": root / "gsa-route-transformer/src/batch.py",
            "evaluate.py": root / "gsa-route-transformer/src/evaluate.py",
            "train_gsa_rt.py": root / "gsa-route-transformer/src/train_gsa_rt.py",
        }.items():
            self.assertEqual(
                hashlib.sha256(path.read_bytes()).hexdigest(), cfg["source"][k]
            )
        self.assertEqual(
            hashlib.sha256(
                (root / "route-transformer/lab/terminal.py").read_bytes()
            ).hexdigest(),
            "3c66779d22e642c9953cd8add4c4ac36ff5fac3e0109547a7dad2d72ee98543d",
        )


if __name__ == "__main__":
    unittest.main()
