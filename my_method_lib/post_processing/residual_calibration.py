"""Editable matured-feedback calibration mechanisms, not transferable fitted state.

Inputs are already-filtered historical baseline/target pairs [origin, channel,
horizon]. The caller must establish timestamp provenance and maturity. These
mechanisms apply to the same predictor that produced the historical forecasts.
"""
import numpy as np


def _inputs(predictions, targets, current, window, minimum, strength):
    p, y, c = (np.asarray(a, dtype=float) for a in (predictions, targets, current))
    if p.ndim != 3 or p.shape != y.shape or c.shape != (1, *p.shape[1:]):
        raise ValueError('expected history [origin, channel, horizon] and current [1, channel, horizon]')
    if not np.isfinite(c).all() or not isinstance(window, int) or window < 1 or not isinstance(minimum, int) or minimum < 1:
        raise ValueError('finite current prediction and positive window/minimum required')
    if not np.isfinite(strength) or not 0 <= strength <= 1:
        raise ValueError('strength must be in [0, 1]')
    return p[-window:], y[-window:], c


def median_calibration(predictions, targets, current, *, window=56, min_support=3, strength=0.5):
    """Add per-cell median historical residual; unsupported cells stay unchanged."""
    p, y, c = _inputs(predictions, targets, current, window, min_support, strength)
    residual = np.ma.masked_invalid(y - p)
    count = np.sum(~np.ma.getmaskarray(residual), axis=0)
    median = np.ma.filled(np.ma.median(residual, axis=0), 0.0)
    return c + strength * np.where(count >= min_support, median, 0.0)[None, :, :]


def phase_calibration(predictions, targets, current, past_phases, current_phase, *,
                      window=56, min_support=3, min_phase_support=3,
                      pseudocount=12.0, strength=0.5, mode='absolute',
                      min_forecast=None, ratio_clip=0.5):
    """Shrink same-phase residual mean toward overall mean per channel/lead.

    `past_phases` has one issue-time-known label per history origin. The relative
    mode requires a caller-specified positive threshold in the target's units.
    A missing current phase falls back to the unconditional mean. Unavailable or
    unsupported cells are left unchanged. No future labels may enter the inputs.
    """
    full_p = np.asarray(predictions)
    phases = np.asarray(past_phases)
    if full_p.ndim != 3 or phases.ndim != 1 or len(phases) != len(full_p):
        raise ValueError('one historical phase is required per origin')
    p, y, c = _inputs(predictions, targets, current, window, min_support, strength)
    phases = phases[-window:]
    if not isinstance(min_phase_support, int) or min_phase_support < 1 or not np.isfinite(pseudocount) or pseudocount < 0:
        raise ValueError('invalid phase support or pseudocount')
    valid = np.isfinite(p) & np.isfinite(y)
    if mode == 'relative':
        if min_forecast is None or not np.isfinite(min_forecast) or min_forecast <= 0 or not np.isfinite(ratio_clip) or ratio_clip <= 0:
            raise ValueError('relative mode requires an explicit positive threshold and ratio clip')
        valid &= p > min_forecast
        r = np.divide(y - p, p, out=np.zeros_like(p), where=valid)
        r = np.clip(r, -ratio_clip, ratio_clip)
        scale = np.where(c[0] > min_forecast, c[0], 0.0)
    elif mode == 'absolute':
        r = np.where(valid, y - p, 0.0)
        scale = np.ones_like(c[0])
    else:
        raise ValueError('mode must be absolute or relative')
    valid &= np.isfinite(r)
    count = valid.sum(axis=0)
    total = np.divide(np.where(valid, r, 0).sum(axis=0), count, out=np.zeros_like(c[0]), where=count > 0)
    matches = np.zeros(len(phases), dtype=bool) if current_phase is None else (phases == current_phase)
    matched = valid & matches[:, None, None]
    phase_count = matched.sum(axis=0)
    phase_mean = np.divide(np.where(matched, r, 0).sum(axis=0), phase_count, out=np.zeros_like(c[0]), where=phase_count > 0)
    weight = np.divide(phase_count, phase_count + pseudocount, out=np.zeros_like(c[0]), where=(phase_count >= min_phase_support) & (phase_count + pseudocount > 0))
    correction = np.where(count >= min_support, (total + weight * (phase_mean - total)) * scale, 0.0)
    return c + strength * correction[None, :, :]
