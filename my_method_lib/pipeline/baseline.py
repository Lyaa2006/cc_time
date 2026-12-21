"""Control: return the existing frozen backbone point forecast."""
import numpy as np

EXPERIENCE = {'mechanism': 'Uses the frozen backbone forecast unchanged.', 'caveat': 'This is a baseline control.'}


def pipeline(context, history, baseline, forecast):
    return np.asarray(baseline).copy()
