"""Small, composable pipeline template catalog.

Feature templates validate supplied snapshots; they do not retrieve or establish
provenance for external data. Existing residual implementations remain available
through the legacy tool and are deliberately not duplicated here.
"""
from __future__ import annotations

from typing import Mapping
from dataclasses import dataclass
import numpy as np

from .core import template_tool
from .calendar import build_calendar_phases

# Deliberately small default exploration set; configurations are chosen by callers.
_CATALOG = {
    'preprocessing': {
        'standardize': 'Per-channel standardization with an explicit inverse transform.',
        'linear_detrend': 'Fit and remove a linear trend with an explicit forecast restoration.',
        'harmonic_deseason': 'Remove and restore a fitted periodic harmonic signal.',
        'log1p_transform': 'Apply a reversible log1p transform to nonnegative data.',
    },
    'feature_construction': {
        'calendar_phase': 'Build local calendar phases from issue-time-known timestamps.',
        'context_statistics': 'Construct per-channel recent level and trend from permitted history.',
        'weather_features': 'Validate supplied issue-time weather forecast features.',
        'event_features': 'Validate supplied issue-time event or calendar features.',
    },
    'postprocessing': {
        'periodic_residual': 'Correct residuals by phase, with shrinkage toward the overall residual.',
        'conditional_ridge': 'Fit a shared residual model from supplied known features.',
        'neighbor_residual': 'Share residual information across caller-defined neighbors.',
        'state_analogue': 'Use residuals from similar forecast-time states.',
    },
}

@dataclass(frozen=True)
class TemplateProtocol:
    """Caller-declared permissions; source and evaluator must enforce these too."""
    max_context: int
    allow_weather: bool = False
    allow_events: bool = False
    allow_feedback: bool = False

    def __post_init__(self):
        if isinstance(self.max_context, bool) or not isinstance(self.max_context, int) or self.max_context < 1:
            raise ValueError('max_context must be a positive integer')
        if any(type(x) is not bool for x in (self.allow_weather, self.allow_events, self.allow_feedback)):
            raise ValueError('permissions must be booleans')


def list_pipeline_templates():
    """Return the default candidates grouped by pipeline stage."""
    return {stage: [{'name': name, 'description': description}
                    for name, description in entries.items()]
            for stage, entries in _CATALOG.items()}


def _context(value):
    x = np.asarray(value, dtype=float)
    if x.ndim != 2 or not all(x.shape) or np.isinf(x).any():
        raise ValueError('context must be a nonempty [time, channel] array with no infinity')
    return x


def _snapshot(data):
    values = np.asarray(data['values'], dtype=float)
    if values.ndim < 1 or not all(values.shape) or np.isinf(values).any():
        raise ValueError('values must be a nonempty feature array with no infinity')
    try:
        issue = np.asarray(data['issued_at']).astype('datetime64[ns]')
        available = np.asarray(data['available_at']).astype('datetime64[ns]')
    except (TypeError, ValueError) as exc:
        raise ValueError('valid availability timestamps are required') from exc
    if issue.size != 1 or np.isnat(issue).any() or np.isnat(available).any():
        raise ValueError('issued_at must be scalar and timestamps must not be NaT')
    # Timestamp dimensions may represent any leading dimensions of the data.
    if available.ndim > values.ndim or available.shape != values.shape[:available.ndim]:
        raise ValueError('available_at must be scalar or match leading feature dimensions')
    if np.any(available > issue.reshape(())):
        raise ValueError('features were not available at issue time')
    provenance = data.get('provenance')
    if not isinstance(provenance, Mapping) or not provenance:
        raise ValueError('feature provenance must be a nonempty mapping')
    return {'features': values.copy(), 'available_at': available.copy(),
            'issued_at': issue.reshape(()), 'provenance': dict(provenance),
            'availability': 'caller_supplied_timestamp_checked'}


def pipeline_template(stage, template, *, data, protocol, options=None):
    """Execute one catalog component, returning stage-specific data and state.

    Weather/event data must already be issue-time snapshots. For historical
    examples call separately at each historical origin, with its own timestamp.
    This function cannot verify external publication or source provenance.
    """
    if stage not in _CATALOG or template not in _CATALOG[stage]:
        raise ValueError(f'unknown pipeline template: {stage!r}/{template!r}')
    if not isinstance(data, Mapping):
        raise ValueError('data must be a mapping')
    if not isinstance(protocol, TemplateProtocol):
        raise ValueError('an explicit TemplateProtocol is required')
    if 'context' in data and len(_context(data['context'])) > protocol.max_context:
        raise ValueError('context exceeds the protocol maximum')
    if template == 'weather_features' and not protocol.allow_weather:
        raise ValueError('weather features are not allowed by this protocol')
    if template == 'event_features' and not protocol.allow_events:
        raise ValueError('event features are not allowed by this protocol')
    options = dict(options or {})
    if stage == 'postprocessing':
        if not protocol.allow_feedback:
            raise ValueError('historical feedback is not allowed by this protocol')
        return template_tool('run', template=template, data=data, options=options)
    if template == 'linear_detrend':
        if options: raise ValueError('linear_detrend takes no options')
        x = _context(data['context'])
        t = np.arange(len(x), dtype=float)
        mask = np.isfinite(x)
        count = mask.sum(axis=0)
        if np.any(count < 2): raise ValueError('linear detrend requires two observations per channel')
        tm = (mask * t[:, None]).sum(axis=0) / count
        ym = np.where(mask, x, 0).sum(axis=0) / count
        delta = np.where(mask, t[:, None] - tm, 0)
        slope = (delta * np.where(mask, x - ym, 0)).sum(axis=0) / (delta ** 2).sum(axis=0)
        intercept = ym - slope * tm
        return {'context': x - (t[:, None] * slope + intercept),
                'state': {'intercept': intercept, 'slope': slope, 'history_length': len(x)}}
    if template == 'harmonic_deseason':
        x = _context(data['context'])
        period = options.pop('period', 24)
        harmonics = options.pop('harmonics', 2)
        if (options or isinstance(period, bool) or not isinstance(period, int) or period < 3
                or isinstance(harmonics, bool) or not isinstance(harmonics, int)
                or harmonics < 1 or 2 * harmonics >= period):
            raise ValueError('invalid period or harmonics')
        if len(x) < 2 * period or not np.isfinite(x).all():
            raise ValueError('harmonic decomposition requires two complete finite periods')
        design = _harmonic_design(np.arange(len(x)), period, harmonics)
        coefficients = np.linalg.lstsq(design, x, rcond=None)[0]
        return {'context': x - design[:, 1:] @ coefficients[1:],
                'state': {'period': period, 'harmonics': harmonics,
                          'history_length': len(x), 'coefficients': coefficients}}
    if template == 'log1p_transform':
        if options: raise ValueError('log1p_transform takes no options')
        x = _context(data['context'])
        if not np.isfinite(x).all() or np.any(x < 0):
            raise ValueError('log1p_transform requires finite nonnegative context')
        return {'context': np.log1p(x)}
    if template == 'context_statistics':
        if options: raise ValueError('context_statistics takes no options')
        x = _context(data['context'])
        if len(x) < 2 or not np.isfinite(x).all():
            raise ValueError('context_statistics requires at least two finite observations per channel')
        return {'features': np.stack((x.mean(axis=0), x.std(axis=0), x[-1] - x[0]), axis=-1),
                'feature_names': ['mean', 'std', 'change']}
    if template == 'standardize':
        if options:
            raise ValueError('standardize takes no options')
        x = _context(data['context'])
        finite = np.isfinite(x)
        count = finite.sum(axis=0)
        if np.any(count == 0):
            raise ValueError('each channel requires at least one finite observation')
        mean = np.where(finite, x, 0).sum(axis=0) / count
        variance = np.where(finite, (x - mean) ** 2, 0).sum(axis=0) / count
        scale = np.sqrt(variance)
        scale[scale == 0] = 1.0
        return {'context': (x - mean) / scale, 'state': {'mean': mean, 'scale': scale}}
    if template == 'calendar_phase':
        return {'features': build_calendar_phases(**dict(data), **options)}
    if options:
        raise ValueError('feature snapshot templates take no options')
    return _snapshot(data)


def inverse_standardize(prediction, state):
    """Restore a standardized forecast whose final two axes are channel, lead."""
    prediction = np.asarray(prediction, dtype=float)
    mean = np.asarray(state['mean'], dtype=float)
    scale = np.asarray(state['scale'], dtype=float)
    if (prediction.ndim < 2 or mean.ndim != 1 or scale.shape != mean.shape
            or prediction.shape[-2] != len(mean) or not np.isfinite(prediction).all()
            or not np.isfinite(mean).all() or not np.isfinite(scale).all() or np.any(scale <= 0)):
        raise ValueError('prediction and standardization state are incompatible')
    return prediction * scale[:, None] + mean[:, None]


def restore_linear_trend(prediction, state):
    """Add a fitted context trend to forecast leads on the original time grid."""
    p = np.asarray(prediction, dtype=float)
    slope = np.asarray(state['slope'], dtype=float)
    intercept = np.asarray(state['intercept'], dtype=float)
    n = state['history_length']
    if (p.ndim < 2 or slope.ndim != 1 or intercept.shape != slope.shape
            or p.shape[-2] != len(slope) or not np.isfinite(p).all()
            or not np.isfinite(slope).all() or not np.isfinite(intercept).all()
            or isinstance(n, bool) or not isinstance(n, int) or n < 2):
        raise ValueError('prediction and trend state are incompatible')
    return p + intercept[:, None] + slope[:, None] * np.arange(n, n + p.shape[-1])


def _harmonic_design(t, period, harmonics):
    phase = 2 * np.pi * np.asarray(t, dtype=float) / period
    return np.column_stack([np.ones(len(phase))] +
                           [f(k * phase) for k in range(1, harmonics + 1)
                            for f in (np.sin, np.cos)])


def restore_harmonic(prediction, state):
    """Restore the periodic component using forecast leads after the context."""
    p = np.asarray(prediction, dtype=float)
    period, harmonics, n = state['period'], state['harmonics'], state['history_length']
    coeff = np.asarray(state['coefficients'], dtype=float)
    if (p.ndim < 2 or not np.isfinite(p).all() or not isinstance(period, int)
            or not isinstance(harmonics, int) or not isinstance(n, int)
            or period < 3 or harmonics < 1 or 2 * harmonics >= period or n < 2 * period
            or coeff.shape != (1 + 2 * harmonics, p.shape[-2]) or not np.isfinite(coeff).all()):
        raise ValueError('prediction and harmonic state are incompatible')
    future = _harmonic_design(np.arange(n, n + p.shape[-1]), period, harmonics)
    return p + (future[:, 1:] @ coeff[1:]).T


def inverse_log1p(prediction):
    """Invert log1p; fail explicitly on overflow or non-finite inputs."""
    p = np.asarray(prediction, dtype=float)
    if not np.isfinite(p).all(): raise ValueError('prediction must be finite')
    with np.errstate(over='ignore', invalid='ignore'):
        result = np.expm1(p)
    if not np.isfinite(result).all(): raise ValueError('inverse log1p overflow')
    return result
