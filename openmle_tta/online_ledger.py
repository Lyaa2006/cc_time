"""Dataset-agnostic forecast ledger and causal historical window selection.

All datetimes are UTC. A row represents one forecast issued at issue_times[i],
with predictions[i] and targets[i] shaped (..., horizon). label_available_at
records when the entire target horizon became available, including delays.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
import json
import numpy as np


def timestamp(value):
    if isinstance(value,str):
        try:value=datetime.fromisoformat(value.replace('Z','+00:00'))
        except ValueError:pass
    if isinstance(value,datetime) and value.tzinfo is not None:
        value=value.astimezone(timezone.utc).replace(tzinfo=None)
    t = np.datetime64(value, 'ns')
    if np.isnat(t):
        raise ValueError('timestamps must not be NaT')
    return t


@dataclass(frozen=True)
class Case:
    index: int
    train_indices: np.ndarray


class ForecastLedger:
    def __init__(self, predictions, targets, issue_times, label_available_at, *, dataset_id,
                 model_id, layout_id, frequency_seconds, protocol, valid_mask=None, protocol_options=None,
                 contexts=None, context_available_at=None):
        self.predictions = np.asarray(predictions)
        self.targets = np.asarray(targets)
        self.issue_times = np.asarray(issue_times, dtype='datetime64[ns]')
        self.label_available_at = np.asarray(label_available_at, dtype='datetime64[ns]')
        self.dataset_id = str(dataset_id)
        self.model_id = str(model_id)
        self.layout_id = str(layout_id)
        self.frequency_seconds = int(frequency_seconds)
        self.protocol = str(protocol)
        self.protocol_options = dict(protocol_options or {})
        self.contexts = None if contexts is None else np.asarray(contexts)
        self.context_available_at = None if context_available_at is None else np.asarray(context_available_at,dtype='datetime64[ns]')
        if not self.dataset_id or not self.model_id or not self.layout_id or not self.protocol or self.frequency_seconds < 1:
            raise ValueError('dataset_id, model_id, layout_id, protocol and positive frequency_seconds are required')
        if self.predictions.ndim < 2 or self.targets.shape != self.predictions.shape:
            raise ValueError('predictions and targets must have identical shape [origin,...,horizon]')
        n = len(self.predictions)
        if self.issue_times.shape != (n,) or self.label_available_at.shape != (n,):
            raise ValueError('one issue and label availability timestamp is required per forecast')
        if (self.contexts is None) != (self.context_available_at is None):
            raise ValueError('contexts and context_available_at must be supplied together')
        if self.contexts is not None:
            if self.contexts.ndim != 3 or self.contexts.shape[0] != n or self.context_available_at.shape != (n,):
                raise ValueError('contexts must be [origin, time, channel], with one availability timestamp per origin')
            if np.isnat(self.context_available_at).any() or np.any(self.context_available_at > self.issue_times):
                raise ValueError('contexts must be available by their own issue time')
        if np.isnat(self.issue_times).any() or np.isnat(self.label_available_at).any():
            raise ValueError('unknown issue or label availability times must not be included')
        if n > 1 and not np.all(self.issue_times[1:] > self.issue_times[:-1]):
            raise ValueError('issue timestamps must be unique and strictly increasing')
        if not np.isfinite(self.predictions).all():
            raise ValueError('frozen forecasts must be finite')
        self.horizon = int(self.predictions.shape[-1])
        if self.horizon < 1:
            raise ValueError('horizon must be positive')
        self.window_end = self.issue_times + np.timedelta64(self.frequency_seconds * self.horizon, 's')
        if np.any(self.label_available_at < self.window_end):
            raise ValueError('complete target availability cannot precede the forecast horizon end')
        self.valid_mask = np.isfinite(self.targets) if valid_mask is None else np.asarray(valid_mask, dtype=bool)
        if self.valid_mask.shape != self.targets.shape:
            raise ValueError('valid_mask must match target shape')
        if np.any(self.valid_mask & ~np.isfinite(self.targets)):
            raise ValueError('a valid target must be finite')

    @classmethod
    def from_npz(cls, path: Path):
        with np.load(path, allow_pickle=False) as z:
            meta = json.loads(str(z['metadata'].item()))
            return cls(z['predictions'], z['targets'], z['issue_times'], z['label_available_at'],
                       dataset_id=meta['dataset_id'], model_id=meta['model_id'],layout_id=meta['layout_id'],frequency_seconds=meta['frequency_seconds'],
                       protocol=meta['protocol'], valid_mask=z['valid_mask'] if 'valid_mask' in z else None,
                       protocol_options=meta.get('protocol_options'),
                       contexts=z['contexts'] if 'contexts' in z else None,
                       context_available_at=z['context_available_at'] if 'context_available_at' in z else None)

    @classmethod
    def from_directory(cls, path: Path):
        """Read a shared rolling trajectory, retaining mmap-backed arrays."""
        path=Path(path);meta=json.loads((path/'metadata.json').read_text())
        if meta.get('status')!='complete':raise ValueError('rolling trajectory is incomplete')
        return cls(np.load(path/'predictions.npy',mmap_mode='r',allow_pickle=False),
                   np.load(path/'targets.npy',mmap_mode='r',allow_pickle=False),
                   np.load(path/'issue_times.npy',allow_pickle=False),
                   np.load(path/'label_available_at.npy',allow_pickle=False),
                   dataset_id=meta['dataset_id'],model_id=meta['model_id'],layout_id=meta['layout_id'],
                   frequency_seconds=meta['frequency_seconds'],protocol=meta['protocol'],
                   valid_mask=np.load(path/'valid_mask.npy',mmap_mode='r',allow_pickle=False),
                   protocol_options=meta.get('protocol_options'),
                   contexts=np.load(path/'contexts.npy',mmap_mode='r',allow_pickle=False) if (path/'contexts.npy').exists() else None,
                   context_available_at=np.load(path/'context_available_at.npy',allow_pickle=False) if (path/'context_available_at.npy').exists() else None)

    def mature_indices(self, as_of):
        current=timestamp(as_of)
        # Existing ledgers retain their historical <= convention. Shared
        # rolling trajectories explicitly opt into decisions before equal-time
        # feedback, as required by trigger_fase.OnlineTrigger.
        if self.protocol_options.get('availability_order')=='strict_before':
            eligible=self.label_available_at < current
        else:
            eligible=self.label_available_at <= current
        return np.flatnonzero((self.issue_times < current) & eligible)

    def train_indices(self, as_of, max_windows, min_windows):
        candidates = self.mature_indices(as_of)
        if len(candidates):
            candidates = candidates[np.any(self.valid_mask[candidates].reshape(len(candidates), -1), axis=1)]
        if max_windows is not None:
            if max_windows < 1:raise ValueError('max_windows must be positive or None')
            candidates = candidates[-max_windows:]
        if len(candidates) < min_windows:
            raise ValueError(f'need {min_windows} completed training windows before {as_of}, found {len(candidates)}')
        return candidates

    def cases(self, cutoff, *, feedback_windows=7, history_windows=56, min_history=1,
              non_overlapping=True):
        """Latest revealed feedback, with training frozen separately at each origin."""
        if feedback_windows < 1 or (history_windows is not None and history_windows < 1) or min_history < 1 or (history_windows is not None and min_history > history_windows):
            raise ValueError('invalid window counts')
        eligible = self.mature_indices(cutoff)
        selected = []
        next_start = timestamp(cutoff)
        for i in eligible[::-1]:
            if not self.valid_mask[i].any():
                continue
            if non_overlapping and self.window_end[i] > next_start:
                continue
            selected.append(int(i))
            next_start = self.issue_times[i]
            if len(selected) == feedback_windows:
                break
        if len(selected) != feedback_windows:
            raise ValueError(f'need {feedback_windows} mature feedback windows, found {len(selected)}')
        return [Case(i, self.train_indices(self.issue_times[i], history_windows, min_history))
                for i in reversed(selected)]

    def training(self, indices):
        target = np.where(self.valid_mask[indices], self.targets[indices], np.nan)
        return self.predictions[indices], target
