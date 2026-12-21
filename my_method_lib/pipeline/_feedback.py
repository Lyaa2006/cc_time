"""Validate explicitly timestamped strictly mature baseline feedback."""
import numpy as np
from my_method_lib.hyperparameters import fit_history_days


def mature_history(history, baseline):
    required = ('base', 'target', 'issue_times', 'label_available_at', 'current_issue_time')
    if any(k not in history for k in required):
        raise ValueError('mature feedback requires predictions, targets and availability timestamps')
    p = np.asarray(history['base'], float)
    y = np.asarray(history['target'], float)
    b = np.asarray(baseline, float)
    issue = np.asarray(history['issue_times'], dtype='datetime64[ns]')
    available = np.asarray(history['label_available_at'], dtype='datetime64[ns]')
    now = np.asarray(history['current_issue_time'], dtype='datetime64[ns]')
    if p.ndim != 3 or y.shape != p.shape or b.shape != (1, *p.shape[1:]):
        raise ValueError('feedback and baseline shapes do not match')
    if issue.shape != (len(p),) or available.shape != (len(p),) or now.ndim != 0:
        raise ValueError('invalid feedback timestamp shapes')
    if np.isnat(now) or np.isnat(issue).any() or np.isnat(available).any():
        raise ValueError('missing feedback timestamps')
    if np.any(issue >= now) or np.any(available >= now) or np.any(available < issue) or np.any(issue[1:] <= issue[:-1]):
        raise ValueError('feedback must be ordered and strictly mature at the current issue time')
    return p, y, issue, now


def cumulative_history(history, baseline, state, *, initial_fit_history_days):
    """Initialize by elapsed days, then append each newly mature origin once.

    Exact median mechanisms retain paired history. The caller owns state and
    must provide a complete, strictly mature stream, stable predictor/channels,
    and persist state only after successful forecast. JSON null represents NaN.
    """
    days = fit_history_days(initial_fit_history_days)
    p, y, issue, now = mature_history(history, baseline)
    shape = list(np.asarray(baseline).shape[1:])
    if state is None:
        initial_start = now - np.timedelta64(days, 'D')
        selected = issue >= initial_start
        bases, targets, issues = [], [], []
    else:
        if state.get('version') != 1 or state.get('initial_fit_history_days') != days or state.get('shape') != shape:
            raise ValueError('state does not match history configuration or shape')
        bases, targets, issues = list(state['bases']), list(state['targets']), list(state['issue_times'])
        initial_start = np.datetime64(state['initial_start'], 'ns')
        previous = np.datetime64(state['last_forecast_origin'], 'ns')
        if previous >= now:
            raise ValueError('state cannot be reused at an earlier origin')
        seen = set(issues)
        selected = np.array([t >= initial_start and str(t) not in seen for t in issue], dtype=bool)
    for idx in np.flatnonzero(selected):
        bases.append(np.where(np.isfinite(p[idx]), p[idx], None).tolist())
        targets.append(np.where(np.isfinite(y[idx]), y[idx], None).tolist())
        issues.append(str(issue[idx]))
    ordered = sorted(range(len(issues)), key=issues.__getitem__)
    issues, bases, targets = ([xs[i] for i in ordered] for xs in (issues, bases, targets))
    new_state = {'version': 1, 'initial_fit_history_days': days, 'initial_start': str(initial_start),
                 'last_forecast_origin': str(now), 'shape': shape,
                 'issue_times': issues, 'bases': bases, 'targets': targets}
    base = np.asarray(bases, dtype=float).reshape((-1, *shape))
    target = np.asarray(targets, dtype=float).reshape((-1, *shape))
    return base, target, np.asarray(issues, dtype='datetime64[ns]'), now, new_state
