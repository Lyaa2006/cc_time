"""Forecast-time weather-conditioned per-cell residual correction."""
from __future__ import annotations
import numpy as np
from .._registry import register
from ._common import positive_int, residual_in_mode


def _feature_arrays(context):
    n, channels, leads = context['past_predictions'].shape
    past = np.asarray(context['past_weather'], dtype=float)
    current = np.asarray(context['current_weather'], dtype=float)
    if past.ndim == 2 and past.shape[0] == n:
        past = past[:, None, None, :]
    elif past.ndim == 3 and past.shape[:2] == (n, channels):
        past = past[:, :, None, :]
    elif past.ndim != 4 or past.shape[:3] != (n, channels, leads):
        raise ValueError('past_weather must be [history, feature], [history, channel, feature], or [history, channel, lead, feature]')
    if past.shape[-1] == 0:
        raise ValueError('weather features must be nonempty')
    f = past.shape[-1]
    if current.shape == (f,):
        current = current[None, None, :]
    elif current.shape == (channels, f):
        current = current[:, None, :]
    elif current.shape != (channels, leads, f):
        raise ValueError('current_weather must be [feature], [channel, feature], or [channel, lead, feature]')
    return np.broadcast_to(past, (n, channels, leads, f)), np.broadcast_to(current, (channels, leads, f))


def _weather_time_checks(context, past, current):
    n, channels, leads, _ = past.shape
    try:
        issue = np.asarray(context['past_issue_times']).astype('datetime64[ns]')
        now = np.asarray(context['issued_at']).astype('datetime64[ns]')
        avail = np.asarray(context['past_weather_available_at']).astype('datetime64[ns]')
        curr_avail = np.asarray(context['current_weather_available_at']).astype('datetime64[ns]')
    except (TypeError, ValueError) as exc:
        raise ValueError('weather availability and issue times must be valid UTC timestamps') from exc
    if issue.shape != (n,) or now.size != 1 or np.isnat(issue).any() or np.isnat(now).any():
        raise ValueError('past_issue_times must be [history] and issued_at a scalar, without NaT')
    now = now.reshape(())
    if np.any(issue >= now):
        raise ValueError('past forecast issue times must be strictly before issued_at')
    if np.any(np.diff(issue.astype('int64')) <= 0):
        raise ValueError('past forecast issue times must be strictly increasing')
    if avail.shape == (n,): avail = avail[:, None, None]
    elif avail.shape == (n, channels): avail = avail[:, :, None]
    elif avail.shape != (n, channels, leads):
        raise ValueError('past_weather_available_at must be [history], [history, channel], or [history, channel, lead]')
    if curr_avail.size == 1: curr_avail = curr_avail.reshape(1, 1)
    elif curr_avail.shape == (channels,): curr_avail = curr_avail[:, None]
    elif curr_avail.shape != (channels, leads):
        raise ValueError('current_weather_available_at must be scalar, [channel], or [channel, lead]')
    avail = np.broadcast_to(avail, (n, channels, leads))
    curr_avail = np.broadcast_to(curr_avail, (channels, leads))
    past_good = np.isfinite(past).all(axis=-1)
    current_good = np.isfinite(current).all(axis=-1)
    if np.any(past_good & (np.isnat(avail) | (avail > issue[:, None, None]))):
        raise ValueError('historical weather must be available by its own forecast issue time')
    if np.any(current_good & (np.isnat(curr_avail) | (curr_avail > now))):
        raise ValueError('current weather must be available by the forecast issue time')


@register('weather_residual', 'Fit per-channel, per-lead residual corrections using issue-time weather forecasts.',
          required_inputs=('past_weather', 'current_weather', 'past_issue_times', 'history_available_at', 'issued_at',
                           'past_weather_available_at', 'current_weather_available_at'))
def weather_residual(context, *, window: int = 120, min_support: int = 30,
                     ridge: float = 50.0, scale_floor: float = 0.05, feature_clip: float = 5.0,
                     residual_mode: str = 'absolute', min_forecast: float = 1.0,
                     ratio_clip: float = 0.5):
    """Fit ridge residual models using any aligned forecast-time weather features.

    Weather columns may include temperature, precipitation, wind, humidity or
    caller-computed transforms. Feature meanings and units must match between
    historical and current inputs. Rows with any missing weather feature or
    residual are excluded per cell. A missing current feature or insufficient
    support leaves the forecast unchanged. External retrieval and source
    provenance remain the caller's responsibility. Availability timestamps
    must reflect actual publication, not just model initialization.
    """
    window = positive_int(window, 'window'); minimum = positive_int(min_support, 'min_support')
    if not np.isfinite(ridge) or ridge < 0 or not np.isfinite(scale_floor) or scale_floor <= 0 or not np.isfinite(feature_clip) or feature_clip <= 0:
        raise ValueError('ridge must be nonnegative; scale_floor and feature_clip must be positive')
    past, current = _feature_arrays(context)
    _weather_time_checks(context, past, current)
    residual, output_scale = residual_in_mode(context, residual_mode, min_forecast, ratio_clip)
    past = past[-window:]; residual = residual[-window:]
    correction = np.zeros(current.shape[:2], dtype=float)
    samples = np.zeros_like(correction, dtype=int)
    for c in range(current.shape[0]):
        for lead in range(current.shape[1]):
            now = current[c, lead]
            if not np.isfinite(now).all() or output_scale[c, lead] == 0: continue
            x = past[:, c, lead]; y = residual[:, c, lead]
            ok = np.isfinite(x).all(axis=1) & np.isfinite(y)
            samples[c, lead] = int(ok.sum())
            if samples[c, lead] < minimum: continue
            x = x[ok]; y = y[ok]
            center = x.mean(axis=0); scale = np.maximum(x.std(axis=0), scale_floor)
            design = np.clip((x-center)/scale, -feature_clip, feature_clip)
            cur = np.clip((now-center)/scale, -feature_clip, feature_clip)
            ymean = y.mean()
            augmented = np.vstack((design, np.sqrt(ridge)*np.eye(design.shape[1])))
            coef = np.linalg.lstsq(augmented, np.concatenate((y-ymean, np.zeros(design.shape[1]))), rcond=None)[0]
            correction[c, lead] = (ymean + cur @ coef) * output_scale[c, lead]
    return correction, {'fitted_cells': int((samples >= minimum).sum()),
                        'missing_current_weather_cells': int((~np.isfinite(current).all(axis=-1)).sum()),
                        'weather_features': int(current.shape[-1]),
                        'minimum_training_samples': int(samples[samples >= minimum].min()) if (samples >= minimum).any() else 0}
