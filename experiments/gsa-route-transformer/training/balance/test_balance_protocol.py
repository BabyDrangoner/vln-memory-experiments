"""Selection, reporting and access checks without navigation assets or a GPU."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from pipeline import ORDERS, TEST, VAL, macro, save, sha
from balance_eval import authorize, decision
from balance_plan import ARMS, BEGIN, CONTROL, N, PARENT, select
from balance_study import completed_goal


def score(sr=78, spl=75):
    return dict(split="dev", n=2890, seed=627, batch=4, sr=sr, spl=spl)


class Boundaries(unittest.TestCase):
    def setUp(self):
        self.old = dict(score(), arm="anneal", step=BEGIN, sha256=PARENT)
        self.rows = [dict(score(), arm=k, step=N) for k in ARMS]

    def test_filters_and_ties(self):
        a, b = self.rows
        self.assertIsNone(select(self.rows, self.old))
        a.update(sr=77.99, spl=80)
        b.update(sr=79, spl=74)
        self.assertIsNone(select(self.rows, self.old))
        b.update(sr=78, spl=76)
        self.assertEqual(select(self.rows, self.old), b)
        a.update(sr=78, spl=76)
        self.assertEqual(select(self.rows, self.old), a)
        b.update(sr=79, spl=75)
        self.assertEqual(select(self.rows, self.old), b)

    def test_dev_only(self):
        for bad in (
            dict(step=321),
            dict(n=2889),
            dict(arm="control"),
            dict(split=TEST[1]),
            dict(split=VAL[0]),
            dict(seed=628),
            dict(batch=8),
            dict(arm="goal"),
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                select([self.rows[0], dict(self.rows[1], **bad)], self.old)
        with self.assertRaises(ValueError):
            select(self.rows[:1], self.old)
        with self.assertRaises(ValueError):
            select(self.rows, dict(self.old, sha256="other"))

    def test_locked_only(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            fork = root / "prev"
            fork.mkdir()
            save(fork / "development.json", {f"anneal-{BEGIN:05d}": self.old})
            save(fork / "status.json", {"phase": "waiting"})
            for name in ("plan", "paired-dev", "eval-source"):
                save(root / (name + ".json"), {})
            data = {f"control-{N:05d}":dict(sha256=CONTROL)}
            recs = {}
            for i, arm in enumerate(ARMS):
                tag = f"{arm}-{N:05d}"
                d = root / "scores" / tag / "627/dev"
                d.mkdir(parents=True)
                save(d / "identity.json", dict(backbone=dict(checkpoint_sha256=arm)))
                row = dict(score(79 + i, 75), identity=sha(d / "identity.json"))
                save(d / "metrics.json", row)
                data[tag] = dict(row, sha256=arm, arm=arm, step=N)
                recs[arm] = dict(sha256=arm)
            save(root / "arms.json", recs)
            save(root / "development.json", data)
            authorize(root, fork, "goal", "goal", "dev", 627)
            for bad in [("probe", 627), ("dev", 628), (TEST[0], 626)]:
                with self.assertRaises(ValueError):
                    authorize(root, fork, "goal", "goal", *bad)
            with self.assertRaises(FileNotFoundError):
                authorize(root, fork, "balance", "balance", VAL[0], 627)
            chosen = decision(root, fork)
            self.assertEqual(chosen["arm"], "balance")
            save(root / "selection.json", chosen)
            with self.assertRaises(ValueError):
                authorize(root, fork, "balance", "balance", VAL[0], 627)
            save(fork / "status.json", {"phase": "complete"})
            for order in ORDERS:
                for split in VAL + TEST:
                    authorize(root, fork, "balance", "balance", split, order)
            with self.assertRaises(ValueError):
                authorize(root, fork, "goal", "goal", TEST[0], 627)
            save(root / "plan.json", {"drift": True})
            with self.assertRaises(ValueError):
                authorize(root, fork, "balance", "balance", TEST[0], 627)

    def test_macro8_and_stop(self):
        ref = {name: [63.525, 58.5125] for name in [*TEST, "User"]}
        reports = [
            {k: dict(sr=63 + 8 * (k == TEST[0]), spl=58 + j) for k in TEST}
            for j in range(3)
        ]
        result = macro(reports, ref)
        self.assertAlmostEqual(result["macro8"]["sr"], 64)
        self.assertAlmostEqual(result["macro8"]["spl"], 59)
        with TemporaryDirectory() as folder:
            root = Path(folder)

            def status(phase, rows):
                save(
                    root / "status.json", dict(phase=phase, comparison=macro(rows, ref))
                )
                return completed_goal(root)

            self.assertFalse(status("evaluate", reports[:1]))
            with self.assertRaises(ValueError):
                status("complete", reports[:2])
            self.assertTrue(status("complete", reports))
            reports[1][TEST[0]]["spl"] = 40
            self.assertFalse(status("complete", reports))
