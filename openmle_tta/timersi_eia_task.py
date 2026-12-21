"""Build a task-local FEV source for one EIA first-trigger window."""
import json
from pathlib import Path

import numpy as np

from .timersi_eia_preflight import PANEL, CUTOFF, audit


def make_dataset(destination, panel=PANEL):
    import pyarrow as pa
    import pyarrow.parquet as pq

    info = audit(panel)
    with np.load(panel, allow_pickle=False) as data:
        times = np.asarray(data['times'], dtype='datetime64[ns]')
        causal = np.asarray(data['causal_inputs'], dtype=np.float32)
        observed = np.asarray(data['observed_targets'], dtype=np.float32)
        channels = json.loads(str(data['metadata'].item()))['channels']
    origin = info['trigger_index']
    start = origin - (72 + 5 * 24)
    stop = origin + 24
    if len(set(channels)) != len(channels):
        raise ValueError('EIA channel IDs must be unique')
    table = pa.table({
        'id': pa.array(channels, type=pa.string()),
        'timestamp': pa.array([times[start:stop] for _ in channels], type=pa.list_(pa.timestamp('ns'))),
        'target': pa.array([observed[start:stop, j] for j in range(len(channels))], type=pa.list_(pa.float32())),
        'causal_input': pa.array([causal[start:stop, j] for j in range(len(channels))], type=pa.list_(pa.float32())),
    })
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, destination)
    return dict(info, dataset=str(destination.resolve()), initial_cutoff=origin-start,
                target='target', past_dynamic_columns=['causal_input'],
                max_context_length=72, min_context_length=72, num_windows=1,
                task_name='eia930_first_trigger_timesfm25', seasonality=24)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(make_dataset(args.output), indent=2))
