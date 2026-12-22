"""EIA pre-test forecast ledger for the independent train-probe workflow."""
from pathlib import Path
import json
import numpy as np
from .datasets import DEFAULT_PANEL, load_panel
from ...online_ledger import ForecastLedger
from ..backbones import checkpoint_for

import os
CACHE_ROOT = Path(os.environ.get('OPENMLE_TRAIN_CACHE_ROOT', '/mnt/lyaa/time_series/outputs/eia930_load_chronos2_train_rollout_cache_v1'))
TRAIN_END = np.datetime64('2025-10-01', 'ns')


def load_train_ledger(backbone):
    if backbone not in ('timesfm25', 'chronos2'):
        raise ValueError('unsupported backbone')
    cache = CACHE_ROOT / ('timesfm25/timesfm25.npz' if backbone == 'timesfm25' else 'chronos2.npz')
    panel = load_panel()
    times, observed, channels = panel.times, panel.observed, panel.channels
    with np.load(cache, allow_pickle=False) as z:
        origins = np.asarray(z['origins'], dtype=int)
        predictions = np.asarray(z['predictions'], dtype=np.float32)
        meta = json.loads(str(z['metadata'].item()))
    if meta['balancing_authorities'] != channels or meta['context'] != 72 or meta['horizon'] != 24:
        raise ValueError('training cache does not match panel protocol')
    if np.any(origins < 72) or np.any(origins + 24 > len(times)) or not np.all(np.diff(times) == np.timedelta64(1, 'h')) or not np.all(np.diff(origins) == 24):
        raise ValueError('training cache origins or panel are not continuous')
    issue = times[origins]
    if np.any(issue >= TRAIN_END) or predictions.shape != (len(issue), len(channels), 24):
        raise ValueError('unexpected training cache shape or date')
    targets = np.stack([observed[i:i+24].T for i in origins])
    ledger = ForecastLedger(predictions, targets, issue, issue + np.timedelta64(24, 'h'),
        dataset_id='eia930', model_id=backbone, layout_id='eia930-train-h24', frequency_seconds=3600,
        protocol='eia930-train', protocol_options={'availability_order': 'strict_before'})
    # The historical cache does not record a checkpoint digest. Limit reuse to its configured default.
    return ledger, {'checkpoint': str(checkpoint_for(backbone)),
                    'checkpoint_provenance': 'default checkpoint assumed; cache contains no checkpoint digest'}
