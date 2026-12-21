"""Lightweight spectral smoothing of forecast-horizon residual shapes."""
from __future__ import annotations
import numpy as np
from .._registry import register
from ._common import positive_int, residual_in_mode, weighted_location


@register('spectral_residual', 'Smooth a historical residual profile using a few Fourier components.')
def spectral_residual(context, *, window: int = 56, min_support: int = 3,
                      max_harmonics: int = 3, half_life: float | None = None,
                      residual_mode: str = 'absolute', min_forecast: float = 1.0,
                      ratio_clip: float = 0.5):
    """Keep the DC and largest Fourier components of each residual profile.

    The transform is over the forecast lead axis, not the history axis. It
    smooths a mean historical residual profile; it does not extrapolate future
    observations or promise to recover missing frequencies. Each lead in a
    channel must have enough historical support; otherwise that channel is
    unchanged. Leads must be equally spaced and ordered, as ensured by caller.
    Fourier periodic boundary assumptions may cause edge artifacts.
    """
    window = positive_int(window, 'window'); minimum = positive_int(min_support, 'min_support')
    if isinstance(max_harmonics, bool) or not isinstance(max_harmonics, (int, np.integer)) or max_harmonics < 0:
        raise ValueError('max_harmonics must be a nonnegative integer')
    residual, output_scale = residual_in_mode(context, residual_mode, min_forecast, ratio_clip)
    residual = residual[-window:]
    if residual.shape[2] < 4:
        raise ValueError('spectral_residual requires at least four equally spaced leads')
    profile, support = weighted_location(residual, minimum, half_life)
    usable = (support >= minimum).all(axis=1)
    coefficients = np.fft.rfft(profile, axis=1)
    # Keep the offset and the largest non-DC frequencies per channel.
    result = np.zeros_like(coefficients)
    result[:, 0] = coefficients[:, 0]
    k = min(int(max_harmonics), coefficients.shape[1] - 1)
    if k:
        indices = np.argsort(-np.abs(coefficients[:, 1:]), axis=1, kind='stable')[:, :k] + 1
        np.put_along_axis(result, indices, np.take_along_axis(coefficients, indices, axis=1), axis=1)
    correction = np.fft.irfft(result, n=profile.shape[1], axis=1)
    correction *= output_scale
    correction[~usable] = 0
    return correction, {'supported_channels': int(usable.sum()), 'kept_harmonics': k,
                        'method': 'lead_axis_fourier_residual_smoothing'}
