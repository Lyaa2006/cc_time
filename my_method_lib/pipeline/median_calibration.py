"""Baseline + robust per-cell median calibration from matured baseline errors.

Eligible only in experiments that permit past predictions and mature targets.
"""
from my_method_lib.pipeline._feedback import mature_history
from my_method_lib.post_processing.residual_calibration import median_calibration
from my_method_lib.pipeline._feedback import cumulative_history
from my_method_lib.hyperparameters import TEMPLATE_PARAMETERS

PARAMETERS = TEMPLATE_PARAMETERS['median_calibration']
EXPERIENCE = {'mechanism': 'Calibrates the backbone using the median of matured historical residuals per channel and lead.', 'caveat': 'Calibration requires comparable baseline forecasts and sufficient mature feedback.'}


def pipeline(context, history, baseline, forecast):
    p, y, _, _ = mature_history(history, baseline)
    return median_calibration(p, y, baseline)


def pipeline_online(context, history, baseline, forecast, state, *, initial_fit_history_days=56):
    p, y, _, _, state = cumulative_history(history, baseline, state, initial_fit_history_days=initial_fit_history_days)
    return median_calibration(p, y, baseline, window=max(1, len(p))), state
