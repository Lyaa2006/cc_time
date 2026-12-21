"""Small Trigger model, train-only metric normalization, and separate decision gate."""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import torch
from torch import nn


@dataclass(frozen=True)
class TriggerConfig:
    window: int = 28
    input_dim: int = 3  # raw MAE, MSE and signed Bias from revealed labels
    hidden_size: int = 32
    smoothing_days: int = 7
    smoothing_gamma: float = 0.25


class TriggerGRU(nn.Module):
    def __init__(self, config: TriggerConfig):
        super().__init__()
        self.config = config
        self.gru = nn.GRU(config.input_dim, config.hidden_size, batch_first=True)
        self.head = nn.Linear(config.hidden_size, 1)

    def forward(self, metrics: torch.Tensor) -> torch.Tensor:
        if metrics.ndim != 3 or metrics.shape[1:] != (self.config.window, self.config.input_dim):
            raise ValueError("expected [batch, window, metric] input")
        _, hidden = self.gru(metrics)
        return self.head(hidden[-1]).squeeze(-1)


class MetricScaler:
    """Fit only on training rows; no baseline or hand-crafted drift statistics."""
    def __init__(self, center=None, scale=None):
        self.center = None if center is None else np.asarray(center, dtype=np.float32)
        self.scale = None if scale is None else np.asarray(scale, dtype=np.float32)

    @staticmethod
    def _transform_raw(x):
        x = np.asarray(x, dtype=np.float32)
        if x.shape[-1] != 3 or not np.isfinite(x).all():
            raise ValueError("metrics must be finite MAE/MSE/Bias triples")
        return np.sign(x) * np.log1p(np.abs(x))

    def fit(self, train):
        x = self._transform_raw(train).reshape(-1, 3)
        self.center = np.median(x, axis=0).astype(np.float32)
        self.scale = np.maximum(np.quantile(x, 0.75, axis=0) - np.quantile(x, 0.25, axis=0), 1e-3).astype(np.float32)
        return self

    def transform(self, x):
        if self.center is None or self.scale is None:
            raise RuntimeError("scaler must be fit on training data")
        return np.clip((self._transform_raw(x) - self.center) / self.scale, -10, 10).astype(np.float32)


def smooth_oracle_labels(hard, trace_keys, cutoffs, *, days=7, gamma=0.25):
    """TLS-like exponential ramp before each observed onset, within its trace only.

    Hard Oracle labels are preserved for evaluation. The ramp is a training
    target constructed retrospectively after the 28-day outcome has matured.
    This is a one-sided adaptation of TLS for a label that marks event onset.
    """
    hard = np.asarray(hard, dtype=np.float32)
    cutoffs = np.asarray(cutoffs, dtype=np.int64)
    if days < 1 or gamma <= 0 or len(hard) != len(trace_keys) or len(hard) != len(cutoffs):
        raise ValueError("invalid smoothing inputs")
    if not np.isin(hard, [0, 1]).all():
        raise ValueError("Oracle labels must be binary")
    soft = hard.copy()
    grouped = {}
    for i, key in enumerate(trace_keys):
        grouped.setdefault(key, []).append(i)
    denom = -np.expm1(-gamma * days)
    for indices in grouped.values():
        indices.sort(key=lambda i: cutoffs[i])
        starts = [i for i in indices if hard[i] == 1 and not any(
            hard[j] == 1 and cutoffs[j] == cutoffs[i] - 1 for j in indices)]
        for onset in starts:
            for i in indices:
                distance = cutoffs[onset] - cutoffs[i]
                if hard[i] == 0 and 0 < distance < days:
                    # q = (exp(-gamma*d) - exp(-gamma*days)) / (1-exp(-gamma*days))
                    q = (np.exp(-gamma * distance) - np.exp(-gamma * days)) / denom
                    soft[i] = max(soft[i], float(q))
    return soft


def episode_weights(hard, trace_keys, cutoffs):
    """Discount adjacent rows in the same Oracle episode without resampling."""
    hard = np.asarray(hard, dtype=np.int8)
    cutoffs = np.asarray(cutoffs, dtype=np.int64)
    if len(hard) != len(trace_keys) or len(hard) != len(cutoffs):
        raise ValueError("episode inputs have different lengths")
    grouped = {}
    for i, key in enumerate(trace_keys):
        grouped.setdefault(key, []).append(i)
    weights = np.ones(len(hard), np.float32)
    for indices in grouped.values():
        indices.sort(key=lambda i: cutoffs[i])
        runs = []
        for i in indices:
            if not runs or hard[i] != hard[runs[-1][-1]] or cutoffs[i] != cutoffs[runs[-1][-1]] + 1:
                runs.append([])
            runs[-1].append(i)
        for run in runs:
            weights[run] = 1.0 / np.sqrt(len(run))
    return weights / weights.mean()


class VersionThreshold:
    """Threshold state is independent of GRU weights and reset per model version."""
    def __init__(self, initial: float, *, false_alarm_fraction: float = 0.01, min_negatives: int = 30):
        if not 0 < initial <= 1 or not 0 < false_alarm_fraction < 1:
            raise ValueError("invalid threshold settings")
        self.initial = float(initial)
        self.value = float(initial)
        self.false_alarm_fraction = float(false_alarm_fraction)
        self.min_negatives = int(min_negatives)
        self.version = None
        self._matured = []

    def set_version(self, version: str):
        if version != self.version:
            self.version = version
            self.value = self.initial
            self._matured = []

    def observe_matured(self, *, version: str, score: float, oracle_label: int, available_at, now):
        if version != self.version:
            raise ValueError("calibration score belongs to a different model version")
        if available_at >= now:
            raise ValueError("cannot calibrate from an unrevealed Oracle label")
        if not np.isfinite(score) or oracle_label not in (0, 1):
            raise ValueError("invalid calibration pair")
        self._matured.append((float(score), int(oracle_label)))
        negatives = np.asarray([s for s, y in self._matured if y == 0])
        if len(negatives) >= self.min_negatives:
            self.value = float(np.quantile(negatives, 1 - self.false_alarm_fraction))
        return self.value

    def decide(self, score: float):
        return bool(score >= self.value)

    def state(self):
        return {"version": self.version, "threshold": self.value, "matured": len(self._matured)}
