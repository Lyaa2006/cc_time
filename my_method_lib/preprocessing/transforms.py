"""Reversible, per-channel representations fitted solely on the given context."""
import numpy as np


def standardize(context):
    """Return fixed-length standardized context and (location, scale).

    NaNs remain missing; all-missing channels are rejected. Constant channels use
    scale one. The caller decides whether the backbone supports missing values.
    """
    x = np.asarray(context, dtype=float)
    if x.ndim != 2 or not x.shape[0] or not x.shape[1] or np.isinf(x).any():
        raise ValueError('context must be a nonempty [time, channel] array without infinity')
    valid = np.isfinite(x)
    count = valid.sum(axis=0)
    if np.any(count == 0):
        raise ValueError('every channel needs an observed context value')
    location = np.nansum(x, axis=0) / count
    scale = np.sqrt(np.nansum((x - location) ** 2, axis=0) / count)
    scale = np.where(scale > 1e-12, scale, 1.0)
    return (x - location) / scale, (location, scale)


def restore_standardized(prediction, state):
    """Restore predictions with trailing axes [channel, horizon]."""
    location, scale = state
    return np.asarray(prediction) * scale[:, None] + location[:, None]


def exposure_rate(context, exposure):
    """Divide by strictly positive known historical exposure; no imputation.

    Only appropriate when target/exposure is a meaningful rate. This returns a
    fixed-length representation, and requires a separate known future exposure
    to restore predictions. It is not a signed net-flow model.
    """
    x = np.asarray(context, dtype=float)
    e = np.asarray(exposure, dtype=float)
    if x.ndim != 2 or e.shape != x.shape or not np.isfinite(e).all() or np.any(e <= 0):
        raise ValueError('exposure must be positive, finite, and match context')
    return x / e


def restore_exposure(rate_forecast, future_exposure):
    """Multiply by known, nonnegative future exposure in [channel, horizon]."""
    p = np.asarray(rate_forecast, dtype=float)
    e = np.asarray(future_exposure, dtype=float)
    if p.ndim < 2 or e.shape != p.shape[-2:] or not np.isfinite(e).all() or np.any(e < 0):
        raise ValueError('future exposure must be finite, nonnegative and match channel/horizon')
    return p * e
