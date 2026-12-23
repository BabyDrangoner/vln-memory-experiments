"""Offline source and annotation-layout checks. No GPU or benchmark data required."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import release


class ReleaseTest(unittest.TestCase):
    def test_repository_sources(self):
        files, cfg = release.sources()
        self.assertEqual(len(cfg['train_geometry']), 61)
        for name in ('src/suite.py', 'src/train_gsa_rt.py', 'src/fast_val.py', 'src/gsa_env.py'):
            self.assertIn(name, files)

    def test_appledouble_and_extra_features_are_rejected(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            names = {'annotations/ESA_Dataset/Validation/Residential/Basic/val.json',
                     'features/b16.hdf5', 'connectivity_full/x_connectivity.json'}
            for name in names:
                p = root / name
                p.parent.mkdir(parents=True, exist_ok=True)
                p.touch()
            (root / 'connectivity_full/scans.txt').write_text('x\n')
            release.verify_layout(root, names)
            for extra in ('annotations/ESA_Dataset/Validation/Residential/Basic/._val.json',
                          'features/duplicate.hdf5'):
                (root / extra).touch()
                with self.assertRaises(ValueError):
                    release.verify_layout(root, names)
                (root / extra).unlink()


if __name__ == '__main__':
    unittest.main()
