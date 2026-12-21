"""TimeRSI example: expanding online baseline residual mean, point forecasts.

Unlike the pipeline(context, ...) examples, this uses TimeRSI's predict_online
contract. Initialization uses the selected number of days of mature origins;
subsequently it adds new origins once and never discards previous contributions.
The initial window is a task-level choice, not an optimized or guaranteed winner.
"""
import numpy as np
from timersi_u1.core import Forecast
from my_method_lib.hyperparameters import TEMPLATE_PARAMETERS, fit_history_days

PARAMETERS = TEMPLATE_PARAMETERS['timersi_online_residual']
EXPERIENCE = {'mechanism': 'Updates a per-channel and lead mean residual from newly matured baseline forecasts.', 'caveat': 'Initial history and later cumulative updates must use the same frozen predictor.'}
MIN_SUPPORT = 3
STRENGTH = 0.5


def predict_online(view, tools, memory, state, *, initial_fit_history_days=56):
    days = fit_history_days(initial_fit_history_days)
    raw = tools.native(view)
    ids = [str(item['id']) for item in view.items]
    origins = [np.datetime64(it['timestamps'][it['y'].shape[1]], 'ns') for it in view.items]
    if not origins or any(t != origins[0] for t in origins):
        raise ValueError('a common forecast origin is required')
    now = origins[0]
    rows = [r for r in memory if r.get('source') == 'raw' and r.get('starts')]
    rows.sort(key=lambda row: np.datetime64(row['starts'][0], 'ns'))
    if state is None:
        initial_start = now - np.timedelta64(days, 'D')
        rows = [r for r in rows if np.datetime64(r['starts'][0], 'ns') >= initial_start]
        total = np.zeros_like(raw.point, dtype=float)
        count = np.zeros_like(raw.point, dtype=int)
        seen = set()
    else:
        if state.get('initial_fit_history_days') != days:
            raise ValueError('state belongs to a different initial history length')
        if state['ids'] != ids:
            raise ValueError('channel order changed since online state initialization')
        total = np.asarray(state['sum'], float)
        count = np.asarray(state['count'], int)
        if total.shape != raw.point.shape or count.shape != raw.point.shape:
            raise ValueError('forecast shape changed since online state initialization')
        if np.datetime64(state['last_forecast_origin'], 'ns') >= now:
            raise ValueError('state cannot be reused at an earlier origin')
        initial_start = np.datetime64(state['initial_start'], 'ns')
        seen = set(state['seen_issues'])
        rows = [r for r in rows if np.datetime64(r['starts'][0], 'ns') >= initial_start
                and str(np.datetime64(r['starts'][0], 'ns')) not in seen]
    for row in rows:
        if row['ids'] != ids or row['targets'] != list(view.targets):
            raise ValueError('historical IDs or target order changed')
        issue = np.datetime64(row['starts'][0], 'ns')
        key = str(issue)
        if key in seen:
            raise ValueError('duplicate or unordered historical origin')
        residual = np.asarray(row['truth'], float) - np.asarray(row['point'], float)
        if residual.shape != total.shape:
            raise ValueError('historical forecast shape changed')
        valid = np.isfinite(residual)
        total += np.where(valid, residual, 0.0)
        count += valid.astype(int)
        seen.add(key)
    mean = np.divide(total, count, out=np.zeros_like(total), where=count >= MIN_SUPPORT)
    delta = STRENGTH * mean
    result = Forecast(raw.point + delta, raw.quantiles + delta[..., None]).validate()
    return result, {'ids': ids, 'initial_fit_history_days': days, 'sum': total.tolist(), 'count': count.tolist(),
                    'initial_start': str(initial_start), 'last_forecast_origin': str(now),
                    'seen_issues': sorted(seen)}


def predict(view, tools, memory):
    """Stateless compatibility: initialize from history for this call only."""
    return predict_online(view, tools, memory, None)[0]
