"""EIA panel adapter used by the train and test probe workflows."""
from dataclasses import dataclass
import json
import os
from pathlib import Path
import numpy as np

DEFAULT_PANEL = Path('/mnt/lyaa/time_series/data/derived/energybench_eia930_load_v1/panel.npz')

@dataclass(frozen=True)
class Panel:
    times: np.ndarray
    causal: np.ndarray
    observed: np.ndarray
    channels: list

def load_panel(path=None):
    path = Path(path or os.environ.get('OPENMLE_EIA_PANEL', DEFAULT_PANEL))
    with np.load(path, allow_pickle=False) as z:
        return Panel(np.asarray(z['times'], dtype='datetime64[ns]'),
                     np.asarray(z['causal_inputs'], dtype=np.float32),
                     np.asarray(z['observed_targets'], dtype=np.float32),
                     json.loads(str(z['metadata'].item()))['channels'])

def make_research_task(panel, cutoff, backbone, destination):
    """Build the FEV input and causal normalization scales for a trigger."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    import fev
    from ..eia_task_context import fev_task_descriptions
    times, causal, observed, channels = panel.times, panel.causal, panel.observed, panel.channels
    scale_end = min(np.datetime64('2025-10-01', 'ns'), cutoff - np.timedelta64(8, 'D'))
    train_end = int(np.searchsorted(times, scale_end))
    if train_end < 1:
        raise ValueError('No causal observations for research scales')
    scales = np.maximum(causal[:train_end].astype(np.float64).std(axis=0), 1e-6)
    origin = int(np.searchsorted(times, cutoff))
    start, stop = origin - (72 + 8 * 24), origin + 24
    if (origin >= len(times) or times[origin] != cutoff or start < 0 or stop > len(times)
            or not np.all(np.diff(times[start:stop]) == np.timedelta64(1, 'h'))
            or not np.isfinite(causal[start:origin]).all() or len(set(channels)) != len(channels)):
        raise ValueError('Invalid trigger panel or causal history')
    table = pa.table({'id': pa.array(channels, type=pa.string()),
        'timestamp': pa.array([times[start:stop] for _ in channels], type=pa.list_(pa.timestamp('ns'))),
        'target': pa.array([observed[start:stop, j] for j in range(len(channels))], type=pa.list_(pa.float32())),
        'causal_input': pa.array([causal[start:stop, j] for j in range(len(channels))], type=pa.list_(pa.float32()))})
    pq.write_table(table, destination)
    task = fev.Task(dataset_path=str(destination), task_name='eia930_first_trigger_' + backbone,
        initial_cutoff=origin-start, horizon=24, num_windows=1, min_context_length=72,
        max_context_length=72, seasonality=24, target='target', past_dynamic_columns=['causal_input'],
        quantile_levels=[i/10 for i in range(1, 10)], eval_metric='MASE', extra_metrics=[],
        **fev_task_descriptions())
    return task, dict(zip(channels, scales.tolist())), scale_end, start
