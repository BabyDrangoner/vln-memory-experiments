"""Tests for training-only reporting. No datasets or accelerators required."""

from collections import Counter
import fcntl
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch

with patch.object(sys, "path", [str(Path(__file__).parent / "tools"), *sys.path]):
    from monitor import rows, summary, running, marker, digest
    from audit_hybrid import accumulate


class Reports(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_lock(self):
        with (self.root / "run.lock").open("x") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            self.assertTrue(running(self.root))
        self.assertFalse(running(self.root))

    def test_checkpoint(self):
        directory = self.root / "step-00000024"
        directory.mkdir()
        f = directory / "state.pt"
        f.write_bytes(b"xyz")
        record = dict(step=24, bytes=3, sha256=digest(f))
        (directory / "checkpoint.json").write_text(json.dumps(record))
        self.assertEqual(marker(directory), record)
        f.write_bytes(b"bad")
        with self.assertRaises(ValueError):
            marker(directory)

    def test_metrics(self):
        a = dict(
            step=1,
            stream="train_fit",
            seconds=0.25,
            loss=8,
            accuracy=0.5,
            states=8,
            mem_queries=8,
            mem_remote=0,
            mem_hits=0,
            mem_writes=8,
            mem_corrected=0,
            hard_far_high=0,
            hard_far_episodes=0,
            grad_norm=1,
            update_l2=0.1,
        )
        b = dict(a, step=2, stream="aug_fit", states=16, mem_queries=16, accuracy=0.125)
        (self.root / "metrics-1.jsonl").write_text(json.dumps(a) + "\n")
        last = self.root / "metrics-2.jsonl"
        last.write_text(json.dumps(b) + "\n" + '{"step":')
        group = rows(self.root, partial=True)
        self.assertEqual(group, [a, b])
        self.assertEqual(summary(group)["action_accuracy_pct"], 25.0)
        with self.assertRaises(ValueError):
            rows(self.root)
        last.write_text(json.dumps(a) + "\n")
        with self.assertRaisesRegex(ValueError, "duplicate"):
            rows(self.root)
        last.write_text(json.dumps(dict(b, loss=float("nan"))) + "\n")
        with self.assertRaisesRegex(ValueError, "invalid"):
            rows(self.root)

    def test_panel_counts(self):
        # Exclude forced STOPs and near-goal moves from the two STOP diagnostics.
        c = Counter()
        logits = torch.tensor(
            [[2.0, 1.0], [0.0, 2.0], [1.0, 0.0], [1.0, 0.0], [2.0, -torch.inf]]
        )
        accumulate(
            c, logits, torch.tensor([0, 1, 1, 1, 0]), torch.tensor([1, -1, -1, 0, 0])
        )
        self.assertEqual((c["states"], c["correct"]), (5, 3))
        self.assertEqual((c["move"], c["move_correct"]), (3, 1))
        self.assertEqual((c["endpoints"], c["endpoint_stop"]), (1, 1))
        self.assertEqual((c["far"], c["far_stop"]), (2, 1))
        with self.assertRaises(ValueError):
            accumulate(
                c, logits * float("nan"), torch.tensor([0, 1, 1, 1, 0]), torch.zeros(5)
            )


if __name__ == "__main__":
    unittest.main()
