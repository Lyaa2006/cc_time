import os
import unittest
from unittest.mock import patch
import numpy as np
from openmle_tta.timersi_eia_chronos2 import EiaChronos2, TimeRSIChronos2Backend


class FakeForecaster:
    def __init__(self):
        self.calls = []

    def forecast(self, contexts):
        self.calls.append(contexts.copy())
        point = np.repeat(contexts[:, :1], 24, axis=1)
        return point, np.repeat(point[..., None], 9, axis=-1)


def batch(ids, values):
    n = len(ids)
    return dict(item_ids=ids, contexts=[np.full((1, 72), value) for value in values],
                horizon=24, past_only_covariates=[None]*n, past_future_covariates=[None]*n,
                return_quantiles=True, use_symmetric_averaging=True, make_positive=True,
                sort_quantiles=True)


class ChronosBoundaryTest(unittest.TestCase):
    def setUp(self):
        self.backend = TimeRSIChronos2Backend.__new__(TimeRSIChronos2Backend)
        self.backend.channel_order = ['A', 'B', 'C']
        self.backend.forecaster = FakeForecaster()

    def test_reunites_batches_in_canonical_order_and_restores_item_order(self):
        outputs = self.backend.predict_many([batch(['C', 'A'], [3, 1]), batch(['B'], [2])])
        np.testing.assert_array_equal(self.backend.forecaster.calls[0][:, 0], [1, 2, 3])
        self.assertEqual([[item.forecast[0, 0] for item in group] for group in outputs], [[3, 1], [2]])
        self.assertEqual(outputs[0][0].quantiles.shape, (1, 24, 9))

    def test_rejects_missing_duplicate_or_short_series_and_covariates(self):
        cases = [batch(['A', 'B'], [1, 2]), batch(['A', 'B', 'B'], [1, 2, 2])]
        bad = batch(['A', 'B', 'C'], [1, 2, 3]); bad['contexts'][0] = np.ones((1, 73)); cases.append(bad)
        bad = batch(['A', 'B', 'C'], [1, 2, 3]); bad['past_only_covariates'][0] = np.ones((1, 72)); cases.append(bad)
        for value in cases:
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.backend.predict_many([value])
        self.assertFalse(self.backend.forecaster.calls)

    def test_empty_batch_is_not_inferred(self):
        self.assertEqual(self.backend.predict_many([batch([], [])]), [[]])
        self.assertFalse(self.backend.forecaster.calls)

    def test_native_quantile_crossings_are_sorted_without_changing_point(self):
        model = EiaChronos2.__new__(EiaChronos2)
        model.process = type('Process', (), {'stdin': object(), 'stdout': object()})()
        point = np.full((1, 24), 4.0)
        quantiles = np.tile(np.arange(8, -1, -1), (1, 24, 1))
        with patch('openmle_tta.interfaces.timersi_eia_chronos2._send'), patch(
            'openmle_tta.interfaces.timersi_eia_chronos2._receive',
            return_value={'ok': True, 'point': point, 'quantiles': quantiles}):
            actual, q = model.forecast(np.ones((1, 72)))
        np.testing.assert_array_equal(actual, point)
        np.testing.assert_array_equal(q[0, 0], np.arange(9))


if __name__ == '__main__':
    unittest.main()
