"""Shared candidate settings for adaptable templates; no task-wide optimum."""
FIT_HISTORY_DAYS = (56, 90, 180, 365)
PERIOD_HOURS = (12, 24, 168)
TEMPLATE_PARAMETERS = {
    name: {'initial_fit_history_days': {'values': FIT_HISTORY_DAYS, 'default': 56,
           'unit': 'day', 'update': 'cumulative'}}
    for name in ('median_calibration', 'weekday_calibration', 'channel_relationship', 'timersi_online_residual')
}
TEMPLATE_PARAMETERS['periodic_specialist'] = {
    'period_hours': {'values': PERIOD_HOURS, 'unit': 'hour',
                     'requires': 'regular timestamps and at least two complete context cycles'}}


def fit_history_days(value):
    if isinstance(value, bool) or not isinstance(value, int) or value not in FIT_HISTORY_DAYS:
        raise ValueError('initial_fit_history_days must be one of 56, 90, 180, 365')
    return value
