"""Optional role-separated point-forecast fusion; no learned winner weights."""
import numpy as np


def fuse_level_shape(specialist, backbone, *, level_weight=0.5, shape_weight=0.0):
    """Blend backbone disagreement in level and shape separately, in original units.

    Both inputs must be finite arrays with equal shape [..., channel, horizon].
    The specialist must be generated from information available at issue time.
    Weights are exploratory choices; they are not evidence of an improvement.
    This additive version permits signed targets and omits TimeRSI's quantile,
    event-mask, disagreement-gating and trend machinery.
    """
    s = np.asarray(specialist, dtype=float)
    b = np.asarray(backbone, dtype=float)
    if s.ndim < 2 or s.shape != b.shape or not np.isfinite(s).all() or not np.isfinite(b).all():
        raise ValueError('forecasts must be finite and have identical channel/horizon shapes')
    if not 0 <= level_weight <= 1 or not 0 <= shape_weight <= 1:
        raise ValueError('weights must lie in [0, 1]')
    difference = b - s
    level = np.mean(difference, axis=-1, keepdims=True)
    return s + level_weight * level + shape_weight * (difference - level)
