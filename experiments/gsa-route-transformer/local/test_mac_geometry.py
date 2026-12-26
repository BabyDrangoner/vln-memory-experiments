"""Run with python -m unittest discover -s experiments/gsa-route-transformer/local."""

import hashlib
import json
import math
from pathlib import Path
import tempfile
import unittest

import mac_geometry as mg


def _node(name, x, y, edges):
    pose = [0.0] * 16
    pose[3], pose[7] = x, y
    return dict(image_id=name, included=True, pose=pose, unobstructed=edges)


class MacGeometryTest(unittest.TestCase):
    def setUp(self):
        self.rows = [
            _node("a", 0, 0, [False, True, True, False]),
            _node("b", 1, 0, [True, False, False, False]),
            _node("c", 0, 2, [True, False, False, False]),
            _node("d", 0, 8, [False] * 4),
        ]
        self.cache = {
            "s_a": {"b": [15, 0, 0, 0], "c": [12, 0, 0, 0]},
            "s_b": {"a": [21, 0, 0, 0]},
            "s_c": {"a": [18, 0, 0, 0]},
            "s_d": {},
        }

    def test_sweep_order_and_teacher_distances(self):
        geom, dist = mg._scene("s", self.rows, self.cache)
        self.assertEqual([e[0] for e in geom["a"][1]], ["c", "b"])
        self.assertEqual(geom["a"][1][1], ("b", 15, (1, 0, 0), math.pi / 2, 0))
        self.assertEqual(geom["d"][1], [])
        self.assertNotIn("d", dist)
        self.assertEqual(dist["b"]["c"], 3.0)

    def test_bad_edges(self):
        self.rows[0]["unobstructed"][1] = False
        with self.assertRaisesRegex(ValueError, "asymmetric"):
            mg._scene("s", self.rows, self.cache)
        self.rows[1]["unobstructed"][0] = False
        with self.assertRaisesRegex(ValueError, "candidate set"):
            mg._scene("s", self.rows, self.cache)

    def test_projection_checks_angles_and_nearest_view(self):
        for bad in ([16, 0, -math.pi / 6, 0], [15, 0, 0, 0.1], [15, 0, 0.1, 0]):
            with (
                self.subTest(bad=bad),
                self.assertRaisesRegex(ValueError, "projection"),
            ):
                mg._bearing((0, 0, 0), (1, 0, 0), bad)

    def test_scope_checked_before_opening_cache(self):
        roster = mg.ROOT / "experiments/route-transformer/src/roster.json"
        fit = mg._verified_json(mg.FIT_MANIFEST, mg.FIT_SHA256)
        self.assertEqual(
            set(fit["scans"]),
            set(json.loads(roster.read_bytes())["panels"]["train_fit"]),
        )
        for scans in (set(), {"not-train-fit"}):
            with self.assertRaisesRegex(ValueError, "train_fit"):
                mg.load_geometry(Path("/nonexistent"), scans)

    def test_hash_checked_before_parsing(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "fixture.json"
            path.write_bytes(b"{}")
            expected = hashlib.sha256(b"{}").hexdigest()
            self.assertEqual(mg._verified_json(path, expected), {})
            path.write_bytes(b"{")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                mg._verified_json(path, expected)


if __name__ == "__main__":
    unittest.main()
