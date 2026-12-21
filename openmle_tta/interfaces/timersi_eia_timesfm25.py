"""Strict EIA 72-to-24 TimesFM 2.5 inference boundary for a TimeRSI adapter.

This is not a TimeRSI task runner. In particular it does not constrain data
exposed to an agent; the caller must enforce the same limit on its entire view.
"""
from pathlib import Path
from types import SimpleNamespace
import os
import subprocess
import numpy as np


class EiaTimesFM25:
    def __init__(self, checkpoint, *, device='cpu', batch_size=44):
        import timesfm
        import torch

        if device not in ('cpu', 'cuda:0') or batch_size < 1:
            raise ValueError('TimesFM device must be cpu or cuda:0 and batch size positive')
        if device == 'cuda:0' and (not torch.cuda.is_available() or torch.cuda.device_count() != 1):
            raise RuntimeError('TimesFM CUDA requires exactly one visible CUDA device')
        torch.set_num_threads(4)

        self.model = timesfm.TimesFM_2p5_200M_torch(torch_compile=False)
        if str(self.model.model.device) != device:
            raise RuntimeError(f'TimesFM selected {self.model.model.device}, expected {device}')
        self.model.load_checkpoint(str(Path(checkpoint)))
        self.model.compile(timesfm.ForecastConfig(
            max_context=72, max_horizon=24, per_core_batch_size=batch_size, normalize_inputs=True,
            use_continuous_quantile_head=True, force_flip_invariance=True,
            infer_is_positive=True, fix_quantile_crossing=True))

    def forecast(self, contexts):
        """Accept [series, 72], return point [series,24], quantiles [...,9]."""
        x = np.asarray(contexts, dtype=np.float32)
        if x.ndim != 2 or x.shape[0] == 0 or x.shape[1] != 72:
            raise ValueError('EIA model inputs must have shape [series, 72]')
        if not np.isfinite(x).all():
            raise ValueError('EIA model inputs must be finite')
        point, quantiles = self.model.forecast(horizon=24, inputs=list(x))
        point = np.asarray(point)
        quantiles = np.asarray(quantiles)[..., 1:10]
        if point.shape != (len(x), 24) or quantiles.shape != (len(x), 24, 9):
            raise ValueError('Unexpected TimesFM output shape')
        if not np.isfinite(point).all() or not np.isfinite(quantiles).all():
            raise ValueError('Nonfinite TimesFM output')
        return point, quantiles


class TimesFMGPUWorker:
    """Persistent CUDA worker in the existing CUDA-enabled forecasting environment."""
    def __init__(self, checkpoint):
        from .timersi_eia_chronos2 import DEFAULT_PYTHON
        python = Path(os.environ.get('TIMERSI_TIMESFM_PYTHON', str(DEFAULT_PYTHON))).resolve()
        source = Path(os.environ.get('TIMERSI_TIMESFM_SOURCE', '/mnt/lyaa/time_series/foundation_baselines/timesfm/src')).resolve()
        if not python.is_file() or not (source/'timesfm').is_dir():
            raise FileNotFoundError('TimesFM CUDA runtime or source is missing')
        env = os.environ.copy()
        env['PYTHONPATH'] = os.pathsep.join([str(Path(__file__).resolve().parents[1]), str(source)])
        self.process = subprocess.Popen([str(python), '-u', '-m', 'openmle_tta.timersi_eia_timesfm25_worker', str(checkpoint)],
                                        stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=env)

    def forecast(self, contexts):
        from .timersi_eia_chronos2 import _send, _receive
        _send(self.process.stdin, np.asarray(contexts, dtype=np.float32))
        try:
            result = _receive(self.process.stdout)
        except EOFError as exc:
            raise RuntimeError(f'TimesFM CUDA worker terminated (exit={self.process.poll()})') from exc
        if not result['ok']:
            raise RuntimeError('TimesFM CUDA worker failed: '+result['error'])
        return result['point'], result['quantiles']

    def close(self):
        from .timersi_eia_chronos2 import _send
        process = getattr(self, 'process', None)
        if process is not None and process.poll() is None:
            try:
                _send(process.stdin, None)
                process.wait(timeout=10)
            except (OSError, EOFError, subprocess.TimeoutExpired):
                process.terminate(); process.wait(timeout=10)
        if process is not None:
            for stream in (process.stdin, process.stdout):
                if stream is not None: stream.close()
            self.process = None


class TimeRSI25Backend:
    """Implement TimeRSI's native batch contract for the fixed EIA protocol.

    Covariates and shorter transformed series are rejected explicitly: treating
    either as supported would silently change the experiment's information set.
    """
    def __init__(self, checkpoint):
        device = os.environ.get('TIMERSI_TIMESFM_DEVICE', 'cpu')
        if device not in ('cpu', 'cuda:0'): raise ValueError('Unsupported TimesFM device')
        self.forecaster = TimesFMGPUWorker(checkpoint) if device == 'cuda:0' else EiaTimesFM25(checkpoint)

    def predict_batch(self, *, contexts, horizon, past_only_covariates,
                      past_future_covariates, return_quantiles,
                      use_symmetric_averaging, make_positive, sort_quantiles):
        if horizon != 24 or not return_quantiles or not use_symmetric_averaging or not sort_quantiles:
            raise ValueError('Unsupported TimeRSI forecast configuration')
        if not make_positive:
            raise ValueError('Signed forecast requires a separately configured backend')
        if any(x is not None for x in past_only_covariates + past_future_covariates):
            raise ValueError('TimesFM 2.5 native covariates are not implemented')
        if len(contexts) != len(past_only_covariates) or len(contexts) != len(past_future_covariates):
            raise ValueError('Inconsistent batch lengths')
        if not contexts:
            return []
        sizes = []
        for item in contexts:
            item = np.asarray(item)
            if item.ndim != 2 or item.shape[1] != 72 or item.shape[0] < 1:
                raise ValueError('Every TimesFM input must contain exactly 72 hours')
            sizes.append(item.shape[0])
        point, quantiles = self.forecaster.forecast(np.concatenate(contexts, axis=0))
        outputs = []
        start = 0
        for count in sizes:
            end = start + count
            outputs.append(SimpleNamespace(forecast=point[start:end], quantiles=quantiles[start:end]))
            start = end
        return outputs
