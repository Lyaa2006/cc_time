"""Audit the EIA information boundary for a first-trigger TimeRSI run."""
import json
from pathlib import Path

import numpy as np

PANEL = Path('/mnt/lyaa/time_series/data/derived/energybench_eia930_load_v1/panel.npz')
CUTOFF = np.datetime64('2025-11-15T00', 'ns')


def audit(path=PANEL, cutoff=CUTOFF):
    with np.load(path, allow_pickle=False) as data:
        times = np.asarray(data['times'], dtype='datetime64[ns]')
        inputs = np.asarray(data['causal_inputs'])
        targets = np.asarray(data['observed_targets'])
        metadata = json.loads(str(data['metadata'].item()))
    i = int(np.searchsorted(times, cutoff))
    if i < 72 + 5 * 24 or i + 24 > len(times) or times[i] != cutoff:
        raise ValueError('Trigger or required hourly history is unavailable')
    if not np.all(np.diff(times[i-72-5*24:i+24]) == np.timedelta64(1, 'h')):
        raise ValueError('EIA hourly time grid is not contiguous')
    if inputs.shape != targets.shape or not np.isfinite(inputs[i-72-5*24:i]).all():
        raise ValueError('Invalid EIA causal inputs')
    folds = []
    # A 24-hour label matures at origin + 24 hours. Strict-before means the
    # immediately preceding window is not yet eligible at the trigger.
    for offset in (5, 4, 3, 2):
        j = i - 24 * offset
        available = times[j] + np.timedelta64(24, 'h')
        if not available < cutoff:
            raise ValueError('A fold label is not strictly mature')
        folds.append(dict(offset_days=offset, origin=str(times[j]),
                          label_available_at=str(available), context_steps=72,
                          valid_targets=int(np.isfinite(targets[j:j+24]).sum())))
    return dict(trigger=str(cutoff), horizon_hours=24, context_hours=72,
                channels=len(metadata['channels']), trigger_index=i,
                folds=folds, future_labels_used=False,
                note='Preflight only; no TimeRSI search has run.')


if __name__ == '__main__':
    print(json.dumps(audit(), indent=2))
