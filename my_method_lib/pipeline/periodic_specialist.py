"""Periodic specialist + role-separated backbone fusion within a fixed window.

This template requires an explicit, dataset-appropriate PERIOD and separately
verified regularly spaced context. No dataset is assigned a period automatically.
"""
import numpy as np
from my_method_lib.post_processing.fusion import fuse_level_shape
from my_method_lib.hyperparameters import PERIOD_HOURS, TEMPLATE_PARAMETERS

PARAMETERS = TEMPLATE_PARAMETERS['periodic_specialist']
EXPERIENCE = {'mechanism': 'Combines the backbone forecast with a periodic pattern from the observed context.', 'caveat': 'The period must be meaningful and supported by complete cycles in the context.'}

# Set after inspecting the dataset and protocol; None disables this hypothesis.
PERIOD = None
LEVEL_WEIGHT = 0.5
SHAPE_WEIGHT = 0.0


def pipeline(context, history, baseline, forecast, *, period_hours=None, frequency_seconds=None):
    x = np.asarray(context, dtype=float)
    base = np.asarray(baseline, dtype=float)
    if x.ndim != 2 or base.ndim != 3 or base.shape[0] != 1 or base.shape[1] != x.shape[1]:
        raise ValueError('expected context [time, channel] and baseline [1, channel, horizon]')
    period = PERIOD
    if period_hours is not None:
        if period_hours not in PERIOD_HOURS or not isinstance(frequency_seconds, int) or isinstance(frequency_seconds, bool) or frequency_seconds < 1:
            raise ValueError('period_hours must be a supported candidate with a positive frequency_seconds')
        seconds = period_hours * 3600
        if seconds % frequency_seconds:
            raise ValueError('period must be an integer number of observations')
        period = seconds // frequency_seconds
    if period is None:
        return base.copy()
    if not isinstance(period, int) or period < 1:
        raise ValueError('PERIOD must be a positive integer or None')
    if len(x) < 2 * period or not np.isfinite(x).all() or not np.isfinite(base).all():
        return base.copy()
    # The input length is unchanged; only complete cycles contribute to the
    # specialist. The caller must establish regular spacing and phase alignment.
    complete = len(x) // period
    pattern = x[-complete * period:].reshape(complete, period, x.shape[1]).mean(axis=0)
    specialist = pattern[np.arange(base.shape[-1]) % period].T[None, :, :]
    return fuse_level_shape(specialist, base, level_weight=LEVEL_WEIGHT, shape_weight=SHAPE_WEIGHT)
