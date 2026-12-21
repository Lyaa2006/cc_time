"""Condition residual correction on caller-provided known event features."""
from __future__ import annotations
from .._registry import register
from .weather import weather_residual


@register('event_residual', 'Fit residual corrections using issue-time-known event features.',
          required_inputs=('past_events', 'current_events', 'past_issue_times', 'history_available_at',
                           'issued_at', 'past_events_available_at', 'current_events_available_at'))
def event_residual(context, *, window: int = 120, min_support: int = 30,
                   ridge: float = 50.0, scale_floor: float = 0.05, feature_clip: float = 5.0,
                   residual_mode: str = 'absolute', min_forecast: float = 1.0,
                   ratio_clip: float = 0.5):
    """Fit per-cell ridge using caller-encoded event presence or intensity.

    Event features must be known by each respective forecast issue, including
    zero/absence labels. A future realized attendance or actual promotion
    outcome is not an issue-time event feature. The caller supplies numeric
    encodings, jurisdiction/channel alignment, and publication provenance.
    Missing current features or insufficient history leave the forecast alone.
    """
    adapted = {**context, 'past_weather': context['past_events'],
               'current_weather': context['current_events'],
               'past_weather_available_at': context['past_events_available_at'],
               'current_weather_available_at': context['current_events_available_at']}
    try:
        correction, diagnostics = weather_residual(adapted, window=window, min_support=min_support,
                                                   ridge=ridge, scale_floor=scale_floor,
                                                   feature_clip=feature_clip, residual_mode=residual_mode,
                                                   min_forecast=min_forecast, ratio_clip=ratio_clip)
    except ValueError as exc:
        raise ValueError(str(exc).replace('weather', 'event')) from exc
    diagnostics['event_features'] = diagnostics.pop('weather_features')
    diagnostics['missing_current_event_cells'] = diagnostics.pop('missing_current_weather_cells')
    return correction, diagnostics
