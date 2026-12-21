import unittest

import numpy as np

from openmle_tta.timersi_eia_timesfm25 import EiaTimesFM25, TimeRSI25Backend
from openmle_tta.timersi_eia_point_objective import channel_errors, aggregate_channels


class FakeModel:
    def forecast(self, *, horizon, inputs):
        assert horizon == 24 and all(len(x) == 72 for x in inputs)
        return np.ones((len(inputs), 24)), np.tile(np.arange(10), (len(inputs), 24, 1))


class BoundaryTest(unittest.TestCase):
    def test_channel_metrics_mask_and_aggregation(self):
        truth=np.array([[[1.], [np.nan]], [[2.], [4.]]])
        pred=np.array([[[3.], [5.]], [[4.], [6.]]])
        values=channel_errors(pred,truth,[2.,1.],['a','b'])
        self.assertEqual(values['a'],{'nMAE':1.,'nMSE':1.,'count':1})
        self.assertEqual(values['b'],{'nMAE':2.,'nMSE':4.,'count':2})
        self.assertEqual(aggregate_channels([values,values])['b'],{'nMAE':2.,'nMSE':4.,'count':4})

    def test_strict_input_and_quantile_mapping(self):
        adapter = EiaTimesFM25.__new__(EiaTimesFM25)
        adapter.model = FakeModel()
        point, quantiles = adapter.forecast(np.ones((2, 72)))
        self.assertEqual(point.shape, (2, 24))
        np.testing.assert_array_equal(quantiles[0, 0], np.arange(1, 10))
        for x in (np.ones((1, 71)), np.ones((1, 73)), np.full((1, 72), np.nan)):
            with self.assertRaises(ValueError):
                adapter.forecast(x)

    def test_native_boundary_rejects_shorter_context_and_covariates(self):
        adapter = EiaTimesFM25.__new__(EiaTimesFM25)
        adapter.model = FakeModel()
        backend = TimeRSI25Backend.__new__(TimeRSI25Backend)
        backend.forecaster = adapter
        args = dict(contexts=[np.ones((2, 72))], horizon=24,
                    past_only_covariates=[None], past_future_covariates=[None],
                    return_quantiles=True, use_symmetric_averaging=True,
                    make_positive=True, sort_quantiles=True)
        result = backend.predict_batch(**args)
        self.assertEqual(result[0].quantiles.shape, (2, 24, 9))
        for update in (dict(contexts=[np.ones((2, 71))]),
                       dict(past_future_covariates=[np.ones((1, 96))])):
            with self.assertRaises(ValueError):
                backend.predict_batch(**{**args, **update})


if __name__ == '__main__':
    unittest.main()
