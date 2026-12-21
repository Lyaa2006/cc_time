"""Residual calibration templates."""
from __future__ import annotations

import numpy as np
from .._registry import register
from ._common import decay_weights, phase_matches, positive_int, residual_in_mode, weighted_location


@register("robust_residual", "Apply a shrunken per-channel, per-lead historical median residual.")
def robust_residual(context, *, window: int = 56, min_support: int = 3,
                    half_life: float | None = None):
    """Robust location correction; unsupported cells fall back to zero correction.

    Common ``strength`` controls the fraction applied (default 0.5). Window
    counts completed forecast origins; it does not implicitly mean calendar days.
    """
    window = positive_int(window, "window"); minimum = positive_int(min_support, "min_support")
    median, count = weighted_location(context["residual"][-window:], minimum, half_life, statistic='median')
    return median, {"supported_cells": int((count >= minimum).sum())}


@register("affine_residual", "Regularized per-channel, per-lead residual correction conditioned on the forecast.")
def affine_residual(context, *, window: int = 56, min_support: int = 3,
                    ridge_multiplier: float = 1.0, gain_clip: float = 0.5,
                    half_life: float | None = None):
    """Fit an intercept and slope using completed forecast/label pairs.

    The ridge reference is the median positive per-cell prediction variance
    across the supplied channels. The same template can be applied selectively;
    supplying a different channel population can change that shared reference.
    """
    window = positive_int(window, "window"); minimum = positive_int(min_support, "min_support")
    if not np.isfinite(ridge_multiplier) or ridge_multiplier < 0 or not np.isfinite(gain_clip) or gain_clip < 0:
        raise ValueError("ridge_multiplier and gain_clip must be finite and nonnegative")
    p = context["past_predictions"][-window:]; r = context["residual"][-window:]
    valid = np.isfinite(r)
    weights = np.where(valid, decay_weights(len(r), half_life)[:, None, None], 0.0)
    denom = weights.sum(axis=0); denom_safe = np.maximum(denom, np.finfo(float).tiny)
    squares = np.square(weights).sum(axis=0)
    count = np.divide(denom * denom, squares, out=np.zeros_like(denom), where=squares > 0)
    mp = (np.where(valid, p, 0.0) * weights).sum(axis=0) / denom_safe
    mr = (np.where(valid, r, 0.0) * weights).sum(axis=0) / denom_safe
    dx = p - mp; dy = r - mr
    variance = (np.where(valid, dx * dx, 0.0) * weights).sum(axis=0) / denom_safe
    covariance = (np.where(valid, dx * dy, 0.0) * weights).sum(axis=0) / denom_safe
    positive = variance[variance > 1e-8]; reference = float(np.median(positive)) if positive.size else 1.0
    divisor = variance + ridge_multiplier * reference
    slope = np.divide(covariance, divisor, out=np.zeros_like(covariance), where=divisor > 0)
    slope = np.clip(slope, -gain_clip, gain_clip)
    correction = np.where(count >= minimum, mr + slope * (context["current_forecast"] - mp), 0.0)
    return correction, {"supported_cells": int((count >= minimum).sum()), "ridge_reference": reference}


@register("periodic_residual", "Shrink a same-phase residual estimate toward its overall historical mean.",
          required_inputs=("past_phases", "current_phase"))
def periodic_residual(context, *, window: int = 168, min_support: int = 3,
                      phase_pseudocount: float = 12.0, min_phase_support: int | None = None,
                      half_life: float | None = None, residual_mode: str = 'absolute',
                      min_forecast: float = 1.0, ratio_clip: float = 0.5):
    """Use caller-supplied phase labels, such as weekday or operating cycle.

    Phases can vary per origin, channel, and lead. Missing or insufficient
    phase labels fall back to the overall historical mean. Phase values must
    be known when each forecast is issued.
    """
    all_residual, output_scale = residual_in_mode(context, residual_mode, min_forecast, ratio_clip)
    window = positive_int(window, "window"); minimum = positive_int(min_support, "min_support")
    if not np.isfinite(phase_pseudocount) or phase_pseudocount < 0:
        raise ValueError("phase_pseudocount must be finite and nonnegative")
    phase_min = minimum if min_phase_support is None else positive_int(min_phase_support, 'min_phase_support')
    selected, current_ok = phase_matches(context['past_phases'], context['current_phase'], context['residual'].shape)
    selected = selected[-window:]; r = all_residual[-window:]
    mean, total = weighted_location(r, minimum, half_life)
    phase_mean, count = weighted_location(np.where(selected, r, np.nan), phase_min, half_life)
    weight = np.divide(count, count + phase_pseudocount, out=np.zeros_like(count, dtype=float),
                       where=(count >= phase_min) & ((count + phase_pseudocount) > 0))
    supported = (total >= minimum) & (output_scale != 0)
    correction = np.where(supported, (mean + weight * (phase_mean - mean)) * output_scale, 0.0)
    return correction, {"supported_cells": int(supported.sum()),
                        "matched_origins": int(selected.any(axis=(1, 2)).sum()),
                        "phase_supported_cells": int(((count >= phase_min) & supported).sum()),
                        "missing_current_phase_cells": int((~current_ok).sum())}
