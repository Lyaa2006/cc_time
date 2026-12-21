"""Caller-defined graph prior for residual correction."""
from __future__ import annotations
import numpy as np
from .._registry import register
from ._common import positive_int, weighted_location


@register('neighbor_residual', 'Blend a channel residual with residuals from caller-defined neighbors.',
          required_inputs=('neighbor_weights', 'graph_available_at', 'history_available_at', 'issued_at'))
def neighbor_residual(context, *, window: int = 56, min_support: int = 3,
                      min_neighbors: int = 2, own_fraction: float = 0.5,
                      statistic: str = 'median', residual_mode: str = 'absolute',
                      min_forecast: float = 1.0, ratio_clip: float = 0.5,
                      half_life: float | None = None):
    """Blend per-channel historical residuals using an issue-time-known graph.

    `neighbor_weights` is a finite nonnegative [channel, channel] matrix;
    row i gives the weights of sources for target channel i. Diagonal entries
    are ignored. The caller decides how the graph is built and must supply its
    actual availability time. Missing neighbor histories are excluded and
    weights are renormalized separately for each lead. If fewer than
    min_neighbors are supported, use only the channel's own residual. Cells
    lacking their own min_support remain unchanged. Absolute mode assumes
    comparable units/scales; relative mode transfers clipped relative errors
    between positive forecasts and rescales by the target forecast.
    """
    window = positive_int(window, 'window')
    minimum = positive_int(min_support, 'min_support')
    neighbor_min = positive_int(min_neighbors, 'min_neighbors')
    if not np.isfinite(own_fraction) or not 0 <= own_fraction <= 1:
        raise ValueError('own_fraction must be between 0 and 1')
    if statistic not in ('mean', 'median') or residual_mode not in ('absolute', 'relative'):
        raise ValueError('statistic must be mean or median and residual_mode absolute or relative')
    if not np.isfinite(min_forecast) or min_forecast < 0 or not np.isfinite(ratio_clip) or ratio_clip < 0:
        raise ValueError('min_forecast and ratio_clip must be finite and nonnegative')
    channels = context['current_forecast'].shape[0]
    weights = np.asarray(context['neighbor_weights'], dtype=float)
    if weights.shape != (channels, channels) or not np.isfinite(weights).all() or np.any(weights < 0):
        raise ValueError('neighbor_weights must be a finite nonnegative [channel, channel] matrix')
    weights = weights.copy()
    np.fill_diagonal(weights, 0.0)
    try:
        graph_time = np.asarray(context['graph_available_at']).astype('datetime64[ns]')
        issue_time = np.asarray(context['issued_at']).astype('datetime64[ns]')
    except (ValueError, TypeError) as exc:
        raise ValueError('graph and issue times must be valid UTC timestamps') from exc
    if graph_time.size != 1 or issue_time.size != 1 or np.isnat(graph_time).any() or np.isnat(issue_time).any():
        raise ValueError('graph_available_at and issued_at must be nonmissing scalar timestamps')
    if graph_time.reshape(()) > issue_time.reshape(()):
        raise ValueError('graph must be available by the forecast issue time')
    residual = context['residual'][-window:]
    if residual_mode == 'relative':
        past = context['past_predictions'][-window:]
        valid = np.isfinite(residual) & np.isfinite(past) & (past > min_forecast)
        residual = np.divide(residual, past, out=np.full_like(residual, np.nan), where=valid)
        residual = np.clip(residual, -ratio_clip, ratio_clip)
    own, count = weighted_location(residual, minimum, half_life, statistic=statistic)
    supported = count >= minimum
    if residual_mode == 'relative':
        supported &= context['current_forecast'] > min_forecast
    source_valid = count >= minimum
    denominator = weights @ source_valid.astype(float)
    neighbor_count = (weights > 0).astype(int) @ source_valid.astype(int)
    numerator = weights @ np.where(source_valid, own, 0.0)
    neighbors = np.divide(numerator, denominator, out=np.zeros_like(own), where=denominator > 0)
    use_neighbor = supported & (neighbor_count >= neighbor_min) & (denominator > 0)
    correction = np.where(use_neighbor, own_fraction * own + (1-own_fraction) * neighbors, own)
    if residual_mode == 'relative': correction = correction * context['current_forecast']
    correction = np.where(supported, correction, 0.0)
    return correction, {'supported_cells': int(supported.sum()),
                        'neighbor_supported_cells': int(use_neighbor.sum()),
                        'fallback_own_cells': int((supported & ~use_neighbor).sum())}
