"""Fixed-window reversible standardization + frozen backbone + restoration."""
import numpy as np
from my_method_lib.preprocessing.transforms import standardize, restore_standardized

EXPERIENCE = {'mechanism': 'Standardizes the observed context before backbone inference and restores the forecast scale.', 'caveat': 'Benefits depend on the backbone and task scale.'}


def pipeline(context, history, baseline, forecast):
    transformed, state = standardize(context)
    result = restore_standardized(forecast(transformed), state)
    baseline = np.asarray(baseline)
    if result.shape != baseline.shape or not np.isfinite(result).all():
        raise ValueError('restored forecast must be finite and match baseline')
    return result
