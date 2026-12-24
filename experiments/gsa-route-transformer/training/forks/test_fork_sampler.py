"""Synthetic CPU checks for filtered training indices and exact resume."""

import copy
import json
import unittest
from types import SimpleNamespace

import numpy as np

from fork_sampler import ForkSampler


def _photo(*adj):
    return (0, 0, 0), [(v, 0, (0, 0, 0), 0, 0) for v in adj]


def _learner():
    def stream():
        # Slot zero must never be considered, even when computing density.
        idx = np.array([0] + [1] * 4 + [2] * 4, dtype=np.int32)
        lengths = [100] + [52] * 4 + [47, 20, 48, 49]
        return SimpleNamespace(
            r=[("dev", ["X"], 0), ("fit", ["A", "B"], 0), ("fit", ["C", "D"], 1)],
            idx=idx,
            ids=np.repeat(np.arange(len(idx)), lengths),
            offset=np.cumsum([0] + lengths),
            lookup=np.arange(1, len(idx), dtype=np.int32),
            N=8,
            pos=0,
            perm=np.arange(8, dtype=np.int32),
        )

    # A->B has 10 then 9 unvisited candidates. C->D has 10 then 10.
    others = list("123456789")
    geom = dict(
        fit=dict(
            A=_photo("B", *others),
            B=_photo("A"),
            C=_photo("D", *others),
            D=_photo("C", "E"),
        )
    )
    return SimpleNamespace(streams=[stream(), stream()], geom=geom)


def _ids(batch):
    return [int(tokens[0]) for scan, path, heading, tokens in batch]


class ForkTests(unittest.TestCase):
    def test_boundaries_and_natural_stream(self):
        learner = _learner()
        sample = ForkSampler(learner, {"fit"}, 17)
        group = json.loads(json.dumps(sample.identity))["groups"]["train_fit"]
        self.assertEqual(
            [group[k]["n"] for k in ("natural", "dense", "long_dense")], [8, 4, 2]
        )
        before = np.random.get_state()
        rows = _ids(sample.draw(0))
        self.assertEqual(sorted(i for i in rows if i < 5), [1, 2, 3, 4])
        self.assertEqual(len(rows), 8)
        self.assertGreaterEqual(sum(i >= 7 for i in rows), 1)
        self.assertEqual([s.pos for s in learner.streams], [4, 0])
        after = np.random.get_state()
        np.testing.assert_array_equal(before[1], after[1])
        self.assertEqual(before[2:], after[2:])
        self.assertNotEqual(rows[:4], [1, 2, 3, 4])

    def test_reshuffle_and_resume(self):
        original = np.random.get_state()
        self.addCleanup(np.random.set_state, original)
        np.random.seed(42)
        learner = _learner()
        sample = ForkSampler(learner, {"fit"}, 7)
        sample.draw(0)
        sample.draw(1)
        state = sample.state_dict()
        # Simulate the refit checkpoint's independent stream and RNG snapshot.
        restored_learner = copy.deepcopy(learner)
        global_state = np.random.get_state()
        expected = [_ids(sample.draw(i % 2)) for i in range(16)]
        restored = ForkSampler(restored_learner, {"fit"}, 7)
        np.random.set_state(global_state)
        restored.load_state_dict(state)
        self.assertEqual(expected, [_ids(restored.draw(i % 2)) for i in range(16)])
        for x, y in zip(learner.streams, restored_learner.streams, strict=True):
            self.assertEqual(x.pos, y.pos)
            np.testing.assert_array_equal(x.perm, y.perm)

    def test_mismatched_lookup_and_checkpoint(self):
        learner = _learner()
        sampler = ForkSampler(learner, {"fit"}, 37)
        sampler.draw(0)
        state = sampler.state_dict()
        with self.assertRaises(ValueError):
            ForkSampler(learner, {"fit"}, 38).load_state_dict(state)
        state["decks"][0][0][1][0] = state["decks"][0][0][1][1]
        with self.assertRaises(ValueError):
            sampler.load_state_dict(state)
        learner.streams[0].lookup[0] = 0
        with self.assertRaises(ValueError):
            ForkSampler(learner, {"fit"}, 37)


if __name__ == "__main__":
    unittest.main()
