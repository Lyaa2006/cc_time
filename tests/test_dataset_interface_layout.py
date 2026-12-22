"""Keep existing EIA entry points compatible with the dataset layout."""
import importlib
import unittest
from pathlib import Path
from unittest.mock import patch


class DatasetInterfaceLayoutTests(unittest.TestCase):
    def test_eia_legacy_modules_are_the_same_modules(self):
        pairs = {
            'interfaces.datasets': 'interfaces.eia930.datasets',
            'interfaces.train_ledger': 'interfaces.eia930.train_ledger',
            'interfaces.test_ledger': 'interfaces.eia930.test_ledger',
            'timersi_eia_chronos2': 'interfaces.eia930.chronos2',
            'timersi_eia_timesfm25': 'interfaces.eia930.timesfm25',
            'timersi_eia_timesfm3': 'interfaces.eia930.timesfm3',
        }
        for legacy, canonical in pairs.items():
            with self.subTest(legacy=legacy):
                self.assertIs(importlib.import_module('openmle_tta.' + legacy),
                              importlib.import_module('openmle_tta.' + canonical))

    def test_patch_via_legacy_path_changes_the_canonical_module(self):
        from openmle_tta.interfaces.eia930 import train_ledger
        with patch('openmle_tta.interfaces.train_ledger.TRAIN_END', 'sentinel'):
            self.assertEqual(train_ledger.TRAIN_END, 'sentinel')

    def test_moved_default_roots_point_to_repository(self):
        from openmle_tta.interfaces.eia930 import test_ledger
        from openmle_tta.interfaces.nycbike import train
        root = Path(__file__).resolve().parents[1]
        self.assertEqual(test_ledger.ROOT, root)
        self.assertEqual(train.ROOT, root)

    def test_nycbike_uses_own_context_and_shared_panel(self):
        from openmle_tta.interfaces.nycbike import train
        from openmle_tta.interfaces.eia930 import datasets
        from openmle_tta.interfaces.panel import Panel
        self.assertEqual(train.CONTEXT, 2048)
        self.assertIs(train.Panel, Panel)
        self.assertIs(datasets.Panel, Panel)


if __name__ == '__main__':
    unittest.main()
