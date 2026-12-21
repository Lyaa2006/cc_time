"""Shared numerical helpers for local templates."""
from __future__ import annotations

import warnings
import numpy as np


def positive_int(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def masked_mean(values: np.ndarray, min_support: int) -> tuple[np.ndarray, np.ndarray]:
    finite = np.isfinite(values)
    count = finite.sum(axis=0)
    total = np.where(finite, values, 0.0).sum(axis=0)
    result = np.divide(total, count, out=np.zeros_like(total, dtype=float), where=count >= min_support)
    return result, count


def masked_median(values: np.ndarray, min_support: int) -> tuple[np.ndarray, np.ndarray]:
    count = np.isfinite(values).sum(axis=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        median = np.nanmedian(values, axis=0)
    return np.where((count >= min_support) & np.isfinite(median), median, 0.0), count


def decay_weights(length: int, half_life: float | None) -> np.ndarray:
    """Weights by origin index; elapsed time need not equal elapsed days."""
    if half_life is None:
        return np.ones(length, dtype=float)
    if isinstance(half_life, bool) or not np.isfinite(half_life) or half_life <= 0:
        raise ValueError('half_life must be a finite positive number of origins')
    return np.exp2(-np.arange(length - 1, -1, -1, dtype=float) / half_life)


def weighted_location(values: np.ndarray, min_support: int, half_life: float | None,
                      *, statistic: str = 'mean'):
    """Masked location and effective sample size; preserve legacy defaults."""
    if half_life is None:
        location, count = (masked_median if statistic == 'median' else masked_mean)(values, min_support)
        return location, count.astype(float)
    w = decay_weights(len(values), half_life).reshape((-1,) + (1,) * (values.ndim - 1))
    valid = np.isfinite(values)
    weights = np.where(valid, w, 0.0)
    sw = weights.sum(axis=0)
    sw2 = np.square(weights).sum(axis=0)
    effective = np.divide(sw * sw, sw2, out=np.zeros_like(sw), where=sw2 > 0)
    if statistic == 'mean':
        total = (np.where(valid, values, 0.0) * weights).sum(axis=0)
        result = np.divide(total, sw, out=np.zeros_like(sw), where=sw > 0)
    elif statistic == 'median':
        order = np.argsort(np.where(valid, values, np.inf), axis=0, kind='stable')
        sorted_values = np.take_along_axis(np.where(valid, values, 0.0), order, axis=0)
        sorted_weights = np.take_along_axis(weights, order, axis=0)
        index = np.argmax(np.cumsum(sorted_weights, axis=0) >= sw[None] / 2, axis=0)
        result = np.take_along_axis(sorted_values, index[None], axis=0)[0]
    else:
        raise ValueError('statistic must be mean or median')
    return np.where(effective >= min_support, result, 0.0), effective


def residual_in_mode(context, mode, min_forecast, ratio_clip):
    """Return residuals and per-cell output scaling for an error mode."""
    if mode not in ('absolute', 'relative'):
        raise ValueError('residual_mode must be absolute or relative')
    if not np.isfinite(min_forecast) or min_forecast < 0 or not np.isfinite(ratio_clip) or ratio_clip < 0:
        raise ValueError('min_forecast and ratio_clip must be finite and nonnegative')
    residual = context['residual']
    current = context['current_forecast']
    if mode == 'absolute':
        return residual, np.ones_like(current)
    past = context['past_predictions']
    valid = np.isfinite(residual) & np.isfinite(past) & (past > min_forecast)
    relative = np.divide(residual, past, out=np.full_like(residual, np.nan), where=valid)
    return np.clip(relative, -ratio_clip, ratio_clip), np.where(current > min_forecast, current, 0.0)


def phase_matches(past_phases, current_phase, shape):
    """Return [history, channel, lead] matches, excluding missing phase labels."""
    n, channels, leads = shape
    past = np.asarray(past_phases, dtype=object)
    current = np.asarray(current_phase, dtype=object)
    if past.shape == (n,):
        past = past[:, None, None]
    elif past.shape == (n, channels):
        past = past[:, :, None]
    elif past.shape != (n, channels, leads):
        raise ValueError('past_phases must be [history], [history, channel], or [history, channel, lead]')
    if current.ndim == 0 or current.shape == (1,):
        current = current.reshape(1, 1)
    elif current.shape == (channels,):
        current = current[:, None]
    elif current.shape != (channels, leads):
        raise ValueError('current_phase must be scalar, [channel], or [channel, lead]')
    def valid(value):
        if value is None:
            return False
        if isinstance(value, (np.datetime64, np.timedelta64)):
            return not np.isnat(value)
        if isinstance(value, (float, np.floating)):
            return bool(np.isfinite(value))
        if isinstance(value, (str, int, bool, np.integer, np.bool_)):
            return True
        raise ValueError('phase labels must be strings, numbers, or datetime64 values')

    past_ok = np.broadcast_to(np.vectorize(valid, otypes=[bool])(past), shape)
    current_ok = np.broadcast_to(np.vectorize(valid, otypes=[bool])(current), (channels, leads))
    past = np.broadcast_to(past, shape)
    current = np.broadcast_to(current, (channels, leads))
    same = np.equal(past, current[None, ...]) & past_ok & current_ok[None, ...]
    return same, current_ok
