"""CPU checks of memory isolation, correction and resume. No assets or GPU needed."""

import copy
import pickle
import random
import unittest

from tour_train import TourMemory


class State:
    def __init__(self, v="A", scan="s"):
        self.v = v
        self.scan = scan
        self.acts = [None, "Y", "B"]

    def enter(self, photo, t):
        self.photo = photo


def geometry(x, *near):
    return (x, 0, 0), [(key, 9, (y, 0, 0), 0.4, 0.8) for key, y in near]


GEOM = {
    "s": {
        "A": geometry(0, ("Y", 1), ("B", 3)),
        "B": geometry(3, ("A", 0), ("C", 5)),
        "C": geometry(5, ("B", 3)),
    }
}
VIEWS = {"s_A": 1, "s_B": 2, "s_C": 3}
DIST = {"s": {"A": {"Y": 1, "B": 3}, "Y": {"G": 3}, "B": {"G": 1.5}}}


def seen_b():
    state = State("B")
    tour = TourMemory({"s"})
    tour.begin([state])
    tour.enter(0, state, 0, GEOM, VIEWS)
    tour.commit()
    return tour


class TourTest(unittest.TestCase):
    def test_physical_acquisition_and_virtual_history(self):
        m = seen_b()
        s = State()
        m.begin([s])
        self.assertEqual(m.enter(0, s, 0, GEOM, VIEWS), 1)
        self.assertEqual(m.correct(0, s, 1, DIST, "G", False), 2)
        self.assertEqual(m.correct(0, s, 1, DIST, "G", True), 1)
        self.assertEqual(m.correct(0, s, 1, DIST, "Y", False), 1)
        self.assertEqual(m.correct(0, s, 0, DIST, "G", False), 0)
        far = copy.deepcopy(DIST)
        far["s"]["B"]["G"] = 2.2
        self.assertEqual(m.correct(0, s, 1, far, "G", False), 1)
        s.v = "B"
        # No sensor data for a recalled node. Both its row and its outgoing
        # edge to C must come from the prior instruction.
        self.assertEqual(m.enter(0, s, 1, {}, {}), 2)
        self.assertEqual(s.photo[1][1][0], "C")
        s.v = "C"
        self.assertEqual(m.enter(0, s, 2, GEOM, VIEWS), 3)
        c = m.commit()
        self.assertEqual(c["mem_hits"], 1)
        self.assertEqual(c["mem_remote"], 1)
        self.assertEqual(c["mem_meters"], 5.0)
        self.assertEqual(c["mem_writes"], 2)
        self.assertEqual(c["mem_corrected"], 1)
        self.assertEqual(c["mem_queries"], 3)

    def test_no_history_before_commit(self):
        m = TourMemory(["s"])
        a, b = State("B"), State("A")
        m.begin([a, b])
        m.enter(0, a, 0, GEOM, VIEWS)
        m.enter(1, b, 0, GEOM, VIEWS)
        self.assertEqual(m.correct(1, b, 1, DIST, "G", False), 1)
        b.v = "B"
        m.enter(1, b, 1, GEOM, VIEWS)
        with self.assertRaises(ValueError):
            m.state_dict()
        with self.assertRaises(ValueError):
            m.begin([b])
        info = m.commit()
        self.assertEqual(info["mem_hits"], 0)
        self.assertEqual(info["mem_meters"], 3.0)
        self.assertEqual(len(m.state_dict()["photos"]), 2)

    def test_no_unobserved_edges_or_dev(self):
        m = TourMemory({"s", "t"})
        with self.assertRaises(ValueError):
            m.begin([State("B", "dev")])
        s = State()
        m.begin([s])
        m.enter(0, s, 0, GEOM, VIEWS)
        s.v = "C"
        # Only A has been observed. B is visible but has no outbound edges yet.
        with self.assertRaisesRegex(ValueError, "no observed directed"):
            m.enter(0, s, 1, {}, {})
        m.commit()
        self.assertEqual(len(m.state_dict()["photos"]), 1)
        t = State("A", "t")
        m.begin([t])
        self.assertEqual(m.enter(0, t, 0, {"t": {"A": geometry(22)}}, {"t_A": 50}), 50)
        self.assertEqual(m.commit()["mem_hits"], 0)

    def test_checkpoint_and_rng(self):
        rng = random.getstate()
        original = seen_b()
        data = pickle.loads(pickle.dumps(original.state_dict()))
        with self.assertRaises(ValueError):
            TourMemory(["other"]).load_state_dict(data)
        restored = TourMemory(["s"])
        restored.load_state_dict(data)
        self.assertEqual(original.state_dict(), restored.state_dict())
        bad = copy.deepcopy(data)
        bad["clock"] += 1
        with self.assertRaises(ValueError):
            restored.load_state_dict(bad)
        for m in original, restored:
            s = State()
            m.begin([s])
            m.enter(0, s, 0, GEOM, VIEWS)
            self.assertEqual(m.correct(0, s, 1, DIST, "G", False), 2)
            s.v = "B"
            self.assertEqual(m.enter(0, s, 1, {}, {}), 2)
            self.assertEqual(m.commit()["mem_hits"], 1)
        self.assertEqual(original.state_dict(), restored.state_dict())
        self.assertEqual(random.getstate(), rng)


if __name__ == "__main__":
    unittest.main()
