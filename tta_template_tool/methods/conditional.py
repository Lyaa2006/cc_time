"""Shared-feature conditional residual adapters."""
from __future__ import annotations

import numpy as np

from .._registry import register
from ._common import positive_int


def _samples(context, window):
    n, channels, leads = context['past_predictions'].shape
    past = np.asarray(context['past_features'], dtype=float)
    current = np.asarray(context['current_features'], dtype=float)
    if past.ndim != 4 or past.shape[:3] != (n, channels, leads) or past.shape[3] < 1 or current.shape != past.shape[1:]:
        raise ValueError('past_features must be [history, channel, lead, feature] and current_features [channel, lead, feature]')
    x = np.concatenate((context['past_predictions'][-window:, ..., None], past[-window:]), axis=-1)
    now = np.concatenate((context['current_forecast'][..., None], current), axis=-1)
    y = context['residual'][-window:]
    valid = np.isfinite(x).all(axis=-1) & np.isfinite(y)
    return x[valid], y[valid], now


@register('conditional_ridge', 'Fit a shared regularized residual model using known forecast-time features.', required_inputs=('past_features', 'current_features'))
def conditional_ridge(context, *, window: int = 168, min_support: int = 20, ridge: float = 1.0):
    """Fit ridge on completed residuals and caller-supplied forecast-time features.

    Features may include calendar or archived weather forecasts available at each
    issue time. A shared model is fit across all supplied channels and leads.
    Missing feature rows are excluded; missing current features get zero correction.
    Features are standardized on the selected training rows only.
    """
    window = positive_int(window, 'window'); minimum = positive_int(min_support, 'min_support')
    if not np.isfinite(ridge) or ridge < 0:
        raise ValueError('ridge must be finite and nonnegative')
    x, y, now = _samples(context, window)
    correction = np.zeros(now.shape[:-1])
    if len(y) >= minimum:
        mean = x.mean(axis=0); scale = x.std(axis=0); scale[scale < 1e-8] = 1.0
        design = (x - mean) / scale
        target = y - y.mean()
        # Least squares remains well-defined when ridge is zero and features are collinear.
        augmented = np.vstack((design, np.sqrt(ridge) * np.eye(design.shape[1])))
        coef = np.linalg.lstsq(augmented, np.concatenate((target, np.zeros(design.shape[1]))), rcond=None)[0]
        valid = np.isfinite(now).all(axis=-1)
        correction[valid] = y.mean() + ((now[valid] - mean) / scale) @ coef
    return correction, {'training_samples': int(len(y)), 'model_fitted': bool(len(y) >= minimum)}


@register('nonlinear_residual', 'Fit a shared nonlinear residual sidecar using known forecast-time features.', required_inputs=('past_features', 'current_features'))
def nonlinear_residual(context, *, window: int = 365, min_support: int = 100,
                       max_iter: int = 100, max_leaf_nodes: int = 15, random_state: int = 0):
    """Train a gradient-boosted residual sidecar on completed historical labels.

    Requires scikit-learn. The model is shared across channels and leads, and is
    fitted afresh on every call. Forecast-time features can encode historical
    observations, residual summaries, or archived weather forecasts; the caller
    must construct them using only information available at each issue time.
    Missing feature rows are excluded; missing current features get zero correction.
    """
    window = positive_int(window, 'window'); minimum = positive_int(min_support, 'min_support')
    max_iter = positive_int(max_iter, 'max_iter'); max_leaf_nodes = positive_int(max_leaf_nodes, 'max_leaf_nodes')
    x, y, now = _samples(context, window)
    correction = np.zeros(now.shape[:-1])
    if len(y) >= minimum:
        try:
            from sklearn.ensemble import HistGradientBoostingRegressor
        except ImportError as exc:
            raise ImportError('nonlinear_residual requires scikit-learn') from exc
        model = HistGradientBoostingRegressor(loss='absolute_error', max_iter=max_iter,
                    max_leaf_nodes=max_leaf_nodes, random_state=random_state, early_stopping=False)
        model.fit(x, y)
        valid = np.isfinite(now).all(axis=-1)
        if valid.any():
            correction[valid] = model.predict(now[valid])
    return correction, {'training_samples': int(len(y)), 'model_fitted': bool(len(y) >= minimum)}
