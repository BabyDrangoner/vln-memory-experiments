"""Offline train_fit filtering, sampler replay, and panorama checks."""

import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import h5py
import numpy as np
import torch

import mac_data as data


class LocalStreams(unittest.TestCase):
    def setUp(self):
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.root = Path(td.name)
        patcher = patch.object(data, "_fit", return_value={"fit"})
        patcher.start()
        self.addCleanup(patcher.stop)
        for index, name in enumerate(data.ANNOTATIONS):
            file = self.root / name
            file.parent.mkdir(parents=True, exist_ok=True)
            rows = [
                dict(scan="held", path=["x"], heading=0.0, instr_encodings=[[999]]),
                dict(
                    scan="fit",
                    path=["a", "b"],
                    heading=1.0,
                    instr_encodings=[[100 * index + i] for i in range(10)],
                ),
            ]
            file.write_text(json.dumps(rows))
        conn = self.root / "connectivity_full"
        conn.mkdir()
        (conn / "fit_connectivity.json").write_text(
            json.dumps([dict(image_id=k, included=k != "x") for k in "axb"])
        )
        self.features = self.root / "features.hdf5"
        with h5py.File(self.features, "w") as f:
            for i, vp in enumerate("ab"):
                f["fit_" + vp] = np.full((36, 515), i, dtype=np.float16)
        self.dataset = self.make()

    def make(self, limit=9, seed=627):
        instance = data.TrainingData(self.root, self.features, limit, seed)
        self.addCleanup(instance.close)
        return instance

    def test_filter_and_epoch(self):
        rng = np.random.RandomState(627)
        expected = [[], []]
        for index in [0, 1, 1, 0, 1]:
            if len(expected[index]) < 8:
                expected[index].extend((rng.permutation(9) + 100 * index).tolist())
            batch = self.dataset.draw(index)
            self.assertTrue(
                all((s, r, h) == ("fit", ["a", "b"], 1.0) for s, r, h, _ in batch)
            )
            self.assertEqual(
                [t.tolist()[0] for _, _, _, t in batch], expected[index][:8]
            )
            del expected[index][:8]

    def test_exact_resume(self):
        d = self.dataset
        d.draw(1)
        buffer = io.BytesIO()
        torch.save(d.state_dict(), buffer)
        buffer.seek(0)
        state = torch.load(buffer, weights_only=True)
        restored = self.make()
        restored.load_state_dict(state)
        for index in (0, 1, 0, 0, 1):
            for a, b in zip(d.draw(index), restored.draw(index), strict=True):
                self.assertEqual(a[:3], b[:3])
                np.testing.assert_array_equal(a[3], b[3])
        self.assertEqual(state["counts"], [0, 8])

    def test_restore_guards(self):
        d = self.dataset
        d.draw(0)
        for instance in (self.make(8), self.make(seed=1)):
            with self.assertRaises(ValueError):
                instance.load_state_dict(d.state_dict())
        for mutate in (
            lambda s: s["counts"].__setitem__(0, -8),
            lambda s: s["orders"][0].zero_(),
            lambda s: s.update(position=900),
        ):
            state = d.state_dict()
            mutate(state)
            with self.assertRaises(ValueError):
                d.load_state_dict(state)
        self.assertEqual(d.counts, [8, 0])

    def test_feature_rows(self):
        self.assertEqual(self.dataset.views, {"fit_a": 0, "fit_b": 1})
        out = self.dataset.photos([1, 0, 1])
        self.assertEqual(out.shape, (3, 36, 512))
        self.assertEqual(out.dtype, np.float32)
        np.testing.assert_array_equal(out[:, 0, 0], [1, 0, 1])
        with self.assertRaises(IndexError):
            self.dataset.photos([-1])

    def test_reject_wrong_asset(self):
        with self.assertRaisesRegex(ValueError, "weights"):
            data.verify(self.root, self.features, self.features)


if __name__ == "__main__":
    unittest.main()
