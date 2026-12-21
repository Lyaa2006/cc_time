import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from openmle_tta.interfaces.backbones import checkpoint_for
from openmle_tta.interfaces.datasets import load_panel, make_research_task


class ProbeInterfaceTests(unittest.TestCase):
    def test_panel_and_research_task(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'panel.npz'
            times = np.datetime64('2024-01-01T00', 'ns') + np.arange(400) * np.timedelta64(1, 'h')
            values = np.arange(800, dtype=np.float32).reshape(400, 2)
            np.savez(path, times=times, causal_inputs=values, observed_targets=values,
                     metadata=json.dumps({'channels': ['a', 'b']}))
            panel = load_panel(path)
            task, scales, scale_end, start = make_research_task(panel, times[300], 'timesfm25', Path(tmp) / 'data.parquet')
            self.assertEqual(task.horizon, 24)
            self.assertEqual(task.initial_cutoff, 264)
            self.assertEqual(start, 36)
            self.assertEqual(scale_end, times[108])
            self.assertEqual(list(scales), ['a', 'b'])

    def test_backbone_configuration(self):
        with patch.dict(os.environ, {'OPENMLE_TIMESFM25_CHECKPOINT': '/tmp/custom'}):
            self.assertEqual(checkpoint_for('timesfm25'), Path('/tmp/custom'))
            self.assertEqual(checkpoint_for('timesfm25', '/tmp/override'), Path('/tmp/override'))
        with self.assertRaises(ValueError):
            checkpoint_for('unknown')


if __name__ == '__main__':
    unittest.main()
