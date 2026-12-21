"""UTC issue-weekday-conditioned baseline calibration, based on mature feedback.

This is an explicit UTC issue-day hypothesis, not local valid-time weekday. Use
only when the dataset's issuance and evaluation protocol makes it meaningful.
"""
import numpy as np
from my_method_lib.pipeline._feedback import mature_history
from my_method_lib.post_processing.residual_calibration import phase_calibration
from my_method_lib.pipeline._feedback import cumulative_history
from my_method_lib.hyperparameters import TEMPLATE_PARAMETERS

PARAMETERS = TEMPLATE_PARAMETERS['weekday_calibration']
EXPERIENCE = {'mechanism': 'Adjusts the backbone with issue-weekday residuals shrunk toward an overall residual.', 'caveat': 'Issue weekdays are UTC and phase support can be limited.'}

MODE = 'absolute'  # 'relative' requires a task-specific positive MIN_FORECAST
MIN_FORECAST = None


def _weekday(times):
    return (np.asarray(times, dtype='datetime64[D]').astype(np.int64) + 3) % 7


def pipeline(context, history, baseline, forecast):
    p, y, issue, now = mature_history(history, baseline)
    return phase_calibration(p, y, baseline, _weekday(issue), int(_weekday(now)),
                             mode=MODE, min_forecast=MIN_FORECAST)


def pipeline_online(context, history, baseline, forecast, state, *, initial_fit_history_days=56):
    p, y, issue, now, state = cumulative_history(history, baseline, state, initial_fit_history_days=initial_fit_history_days)
    return phase_calibration(p, y, baseline, _weekday(issue), int(_weekday(now)),
                             window=max(1, len(p)), mode=MODE, min_forecast=MIN_FORECAST), state
