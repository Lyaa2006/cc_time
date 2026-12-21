"""Supply issue-time-filtered EIA point-forecast history to TimeRSI candidates."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np

DEFAULT_MAX_HISTORY_DAYS = 365


class FullBaselineHistory:
    """Adapt a validated forecast ledger to TimeRSI's existing memory records.

    History is bounded by the view's actual origin, with strict maturity even if
    the source ledger permits equal-time feedback. The precomputed baseline must
    match the native checkpoint and input protocol; the caller validates that.
    """
    def __init__(self, ledger, channel_ids, *, context_times=None, context_values=None, context_steps=72, max_history_days=None):
        self.ledger = ledger
        if max_history_days is not None and (not isinstance(max_history_days, int) or max_history_days < 1):
            raise ValueError('max_history_days must be a positive integer')
        self.max_history_days = max_history_days
        self.context_steps = context_steps
        self.context_times = None if context_times is None else np.asarray(context_times, dtype="datetime64[ns]")
        self.context_values = None if context_values is None else np.asarray(context_values)
        if (self.context_times is None) != (self.context_values is None):
            raise ValueError("context times and values must be supplied together")
        if self.context_times is not None and (self.context_values.shape != (len(self.context_times), len(channel_ids)) or context_steps < 1):
            raise ValueError("historical context panel must align with channel IDs")
        self.channel_ids = list(map(str, channel_ids))
        if len(set(self.channel_ids)) != len(self.channel_ids) or ledger.predictions.ndim != 3 or len(self.channel_ids) != ledger.predictions.shape[1]:
            raise ValueError('history channel IDs must uniquely match the ledger')
        self.by_id = {name: i for i, name in enumerate(self.channel_ids)}

    def visible(self, view):
        ids = [str(item['id']) for item in view.items]
        if len(set(ids)) != len(ids) or any(item not in self.by_id for item in ids):
            raise ValueError('candidate channels do not match the history ledger')
        if len(view.targets) != 1 or view.horizon != self.ledger.horizon:
            raise ValueError('history expects a matching single-target forecast')
        origins = [np.datetime64(item['timestamps'][item['y'].shape[1]], 'ns') for item in view.items]
        if not origins or any(np.isnat(t) or t != origins[0] for t in origins):
            raise ValueError('history requires a common, known forecast origin')
        now = origins[0]
        ledger = self.ledger
        indexes = np.flatnonzero((ledger.issue_times < now) & (ledger.label_available_at < now))
        if self.max_history_days is not None:
            indexes = indexes[ledger.issue_times[indexes] >= now - np.timedelta64(self.max_history_days, 'D')]
        channel_index = np.array([self.by_id[name] for name in ids])
        rows = []
        for index in indexes:
            p = np.asarray(ledger.predictions[index, channel_index], dtype=float)[..., None]
            truth = np.where(ledger.valid_mask[index, channel_index], ledger.targets[index, channel_index], np.nan)[..., None]
            issue = str(ledger.issue_times[index])
            # Native history cache stores points only; do not fabricate quantiles.
            row = {'source': 'raw', 'key': 'ledger:' + issue, 'targets': list(view.targets),
                         'ids': ids, 'starts': [issue] * len(ids),
                         'ends': [str(ledger.window_end[index] - np.timedelta64(ledger.frequency_seconds, 's'))] * len(ids),
                         'label_available_at': str(ledger.label_available_at[index]),
                         'point': p, 'truth': truth, 'quantiles': None}
            if self.context_times is not None:
                pos = int(np.searchsorted(self.context_times, ledger.issue_times[index]))
                if pos < self.context_steps or pos >= len(self.context_times) or self.context_times[pos] != ledger.issue_times[index]:
                    raise ValueError('historical context unavailable for ledger origin')
                ts = self.context_times[pos-self.context_steps:pos+1]
                if np.any(np.diff(ts) != np.timedelta64(ledger.frequency_seconds, 's')):
                    raise ValueError('historical context timestamps are not contiguous')
                row['context'] = self.context_values[pos-self.context_steps:pos, channel_index].copy()
            rows.append(row)
        return rows


def merge_history(provider, view, memory):
    """Prefer ledger raw records over duplicate research raw records."""
    visible = provider.visible(view)
    ledger_starts = {row['starts'][0] for row in visible}
    for row in memory:
        starts = row.get('starts') or []
        if row.get('source') == 'raw' and starts and all(str(np.datetime64(t, 'ns')) in ledger_starts for t in starts):
            continue
        # Research memory may use a weaker equal-time maturity convention.
        # Candidate-only records without explicit strict maturity are not imported.
    return visible


def publish_local_history(directory, provider, latest_view):
    """Publish only history mature before the final public research origin."""
    directory = Path(directory)
    rows = provider.visible(latest_view)
    metadata, arrays = [], {}
    array_keys = {key for row in rows for key, value in row.items() if isinstance(value, np.ndarray)}
    for key in array_keys:
        if not all(key in row and isinstance(row[key], np.ndarray) and row[key].shape == rows[0][key].shape
                   for row in rows):
            raise ValueError(f'inconsistent local history array: {key}')
        arrays[key] = np.stack([row[key] for row in rows])
    for i, row in enumerate(rows):
        item = {}
        for key, value in row.items():
            if isinstance(value, np.ndarray):
                item[key] = {'array': key, 'index': i}
            else:
                item[key] = value
        metadata.append(item)
    np.savez_compressed(directory/'history.npz', **arrays)
    (directory/'history.json').write_text(json.dumps(metadata, allow_nan=False))
    (directory/'history_policy.json').write_text(json.dumps({'max_history_days': provider.max_history_days}) + '\n')
