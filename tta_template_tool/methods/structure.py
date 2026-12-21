"""Templates for repeated state and cross-channel structure."""
from __future__ import annotations

import warnings
import numpy as np
from .._registry import register
from ._common import masked_median, positive_int, residual_in_mode


@register("state_analogue", "Retrieve past forecast-time states and use their realized residuals.",
          required_inputs=("past_states", "current_state"))
def state_analogue(context, *, window: int = 168, neighbors: int = 28, min_support: int = 3,
                   phase_penalty: float = 0.5, same_phase_only: bool = False,
                   residual_mode: str = 'absolute', min_forecast: float = 1.0,
                   ratio_clip: float = 0.5):
    """Correct each channel using residuals from its nearest historical states.

    ``past_states`` is [history, channel, feature] and each row must contain
    only information available at that historical forecast's issue time.
    ``current_state`` is [channel, feature] and contains no current target.
    Optional past_phases/current_phase add a phase penalty or restriction.
    """
    window = positive_int(window, "window"); neighbors = positive_int(neighbors, "neighbors")
    minimum = positive_int(min_support, "min_support")
    if not np.isfinite(phase_penalty) or phase_penalty < 0:
        raise ValueError("phase_penalty must be finite and nonnegative")
    past_states = np.asarray(context["past_states"], dtype=float)
    current = np.asarray(context["current_state"], dtype=float)
    n, channels, _ = context["past_predictions"].shape
    if past_states.ndim != 3 or past_states.shape[:2] != (n, channels) or current.shape != past_states.shape[1:] or past_states.shape[2] < 1:
        raise ValueError("past_states must be [history, channel, feature] and current_state [channel, feature]")
    all_residual, output_scale = residual_in_mode(context, residual_mode, min_forecast, ratio_clip)
    past = past_states[-window:].copy(); residual = all_residual[-window:]
    past[~np.isfinite(past)] = np.nan; current = np.where(np.isfinite(current), current, np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        mean = np.nanmean(past, axis=0); std = np.nanstd(past, axis=0)
    mean = np.nan_to_num(mean, nan=0.0); std = np.maximum(np.nan_to_num(std, nan=1.0), 0.05)
    historical = np.where(np.isfinite(past), past, mean[None]); now = np.where(np.isfinite(current), current, mean)
    distance = np.square(np.clip((historical - now) / std, -5, 5)).sum(axis=2)
    has_past = "past_phases" in context; has_current = "current_phase" in context
    if has_past != has_current:
        raise ValueError("past_phases and current_phase must be provided together")
    if same_phase_only and not has_past:
        raise ValueError("same_phase_only requires phase inputs")
    if has_past:
        phases = np.asarray(context["past_phases"]); phase = np.asarray(context["current_phase"])
        if phases.shape != (n,) or phase.size != 1:
            raise ValueError("past_phases must be [history] and current_phase a scalar")
        match = phases[-window:] == phase.reshape(()).item()
        distance += (~match[:, None]) * phase_penalty
        if same_phase_only:
            distance[~match] = np.inf
    k = min(neighbors, len(residual)); indices = np.argsort(distance, axis=0)[:k]
    chosen_dist = np.take_along_axis(distance, indices, axis=0)
    samples = residual[indices, np.arange(channels)[None, :], :]
    samples = np.where(np.isfinite(chosen_dist)[:, :, None], samples, np.nan)
    median, count = masked_median(samples, minimum)
    return median * output_scale, {"supported_cells": int(((count >= minimum) & (output_scale != 0)).sum()), "neighbors_considered": k}


@register("lowrank_residual", "Apply a low-rank approximation of the historical channel-by-lead residual matrix.")
def lowrank_residual(context, *, window: int = 56, min_support: int = 3, rank: int = 4,
                     direct_fraction: float = 0.5, scale_floor: float = 0.5,
                     residual_mode: str = 'absolute', min_forecast: float = 1.0,
                     ratio_clip: float = 0.5):
    """Decompose a normalized robust residual matrix; optionally blend the direct residual.

    All supplied channels contribute to the SVD, even if only a subset is later
    corrected. Missing-history cells are filled with zero correction before SVD.
    """
    window = positive_int(window, "window"); minimum = positive_int(min_support, "min_support")
    rank = positive_int(rank, "rank")
    if not np.isfinite(direct_fraction) or not 0 <= direct_fraction <= 1:
        raise ValueError("direct_fraction must be in [0, 1]")
    if not np.isfinite(scale_floor) or scale_floor <= 0:
        raise ValueError("scale_floor must be positive")
    all_residual, output_scale = residual_in_mode(context, residual_mode, min_forecast, ratio_clip)
    residual = all_residual[-window:]; median, count = masked_median(residual, minimum)
    p = context["past_predictions"][-window:]; good = np.isfinite(p)
    denominator = good.sum(axis=(0, 2)); total = np.where(good, np.abs(p), 0).sum(axis=(0, 2))
    scale = np.maximum(np.divide(total, denominator, out=np.zeros_like(total), where=denominator > 0), scale_floor)
    if residual_mode == 'relative': scale = np.ones_like(scale)
    u, singular, vt = np.linalg.svd(median / scale[:, None], full_matrices=False)
    effective = min(rank, len(singular)); lowrank = ((u[:, :effective] * singular[:effective]) @ vt[:effective]) * scale[:, None]
    correction = np.where(count >= minimum, direct_fraction * median + (1 - direct_fraction) * lowrank, 0.0)
    return correction * output_scale, {"supported_cells": int(((count >= minimum) & (output_scale != 0)).sum()), "effective_rank": effective}
