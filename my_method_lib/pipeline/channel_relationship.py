"""Calibrate from an explicitly selected channel relationship graph.

The caller prepares and selects graph weights; zero rows use own residuals.
This pipeline does not infer geography or decide source quality.
"""
import numpy as np
from my_method_lib.pipeline._feedback import mature_history
from my_method_lib.post_processing.geographic import geographic_calibration
from my_method_lib.pipeline._feedback import cumulative_history
from my_method_lib.hyperparameters import TEMPLATE_PARAMETERS

PARAMETERS = TEMPLATE_PARAMETERS['channel_relationship']
EXPERIENCE = {'mechanism': 'Blends own residual calibration with residuals from related channels.', 'caveat': 'The channel graph must be available at prediction time and residual units must be comparable.'}


def pipeline(context, history, baseline, forecast):
    p, y, _, _ = mature_history(history, baseline)
    graph = history.get('channel_relationship')
    weights = np.zeros((p.shape[1], p.shape[1])) if graph is None else np.asarray(graph['weights'], float)
    return geographic_calibration(p, y, baseline, weights)


def pipeline_online(context, history, baseline, forecast, state, *, initial_fit_history_days=56):
    p, y, _, _, state = cumulative_history(history, baseline, state, initial_fit_history_days=initial_fit_history_days)
    graph = history.get('channel_relationship')
    weights = np.zeros((p.shape[1], p.shape[1])) if graph is None else np.asarray(graph['weights'], float)
    return geographic_calibration(p, y, baseline, weights, window=max(1, len(p))), state
