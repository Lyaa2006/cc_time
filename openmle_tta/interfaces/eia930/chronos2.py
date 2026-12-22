"""Strict 72-to-24 Chronos-2 adapter for the TimeRSI EIA backend contract.

The legacy EIA baseline forecasts all channels jointly as one multivariate
item. TimeRSI splits items into transport batches, so predict_many reunites all
batches before inference. The model worker uses the existing Chronos environment.
"""
from pathlib import Path
from types import SimpleNamespace
import os
import json
import pickle
import struct
import subprocess
import numpy as np

DEFAULT_CHECKPOINT = Path('/mnt/lyaa/time_series/search_improve/models/chronos-2')
DEFAULT_PYTHON = Path('/home/lyaa/miniconda3/envs/horizon-tslib/bin/python')
DEFAULT_SOURCE = Path('/mnt/lyaa/time_series/chronos-forecasting/src')


def _send(stream, value):
    payload = pickle.dumps(value, protocol=5)
    stream.write(struct.pack('!Q', len(payload)))
    stream.write(payload)
    stream.flush()


def _receive(stream):
    def read_exact(n):
        data = bytearray()
        while len(data) < n:
            piece = stream.read(n-len(data))
            if not piece:
                raise EOFError('Chronos-2 worker closed its pipe')
            data.extend(piece)
        return bytes(data)
    size = struct.unpack('!Q', read_exact(8))[0]
    if size > 512 * 1024 * 1024:
        raise ValueError('Chronos-2 worker response exceeds limit')
    return pickle.loads(read_exact(size))


class EiaChronos2:
    """A persistent, local-only model worker; point forecast is quantile 0.5."""
    def __init__(self, checkpoint, *, python=None, source=None, device=None):
        checkpoint = Path(checkpoint).resolve()
        python = Path(python or os.environ.get('TIMERSI_CHRONOS2_PYTHON', str(DEFAULT_PYTHON))).resolve()
        source = Path(source or os.environ.get('TIMERSI_CHRONOS2_SOURCE', str(DEFAULT_SOURCE))).resolve()
        device = device or os.environ.get('TIMERSI_CHRONOS2_DEVICE', 'cpu')
        if device != 'cpu' and not device.startswith('cuda:'):
            raise ValueError('Chronos-2 device must be cpu or cuda:N')
        if not (checkpoint / 'model.safetensors').is_file() or not (checkpoint / 'config.json').is_file():
            raise FileNotFoundError('Chronos-2 local checkpoint is incomplete')
        if not python.is_file() or not (source / 'chronos').is_dir():
            raise FileNotFoundError('Chronos-2 runtime or source is missing')
        project = Path(__file__).resolve().parents[3]
        env = os.environ.copy()
        if device == 'cpu':
            env['CUDA_VISIBLE_DEVICES'] = ''
        env['TIMERSI_CHRONOS2_DEVICE'] = device
        env['PYTHONPATH'] = os.pathsep.join([str(project), str(source)])
        self.process = subprocess.Popen([str(python), '-u', '-m', 'openmle_tta.timersi_eia_chronos2_worker', str(checkpoint)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=env)

    def forecast(self, contexts):
        x = np.asarray(contexts, dtype=np.float32)
        if x.ndim != 2 or x.shape[0] == 0 or x.shape[1] != 72 or not np.isfinite(x).all():
            raise ValueError('Chronos-2 requires finite [series, 72] inputs')
        _send(self.process.stdin, x)
        try:
            response = _receive(self.process.stdout)
        except EOFError as exc:
            raise RuntimeError(f'Chronos-2 worker terminated (exit={self.process.poll()})') from exc
        if not response['ok']:
            raise RuntimeError('Chronos-2 worker failed: ' + response['error'])
        point = np.asarray(response['point']); quantiles = np.asarray(response['quantiles'])
        if point.shape != (len(x), 24) or quantiles.shape != (len(x), 24, 9):
            raise ValueError('Unexpected Chronos-2 output shape')
        if not np.isfinite(point).all() or not np.isfinite(quantiles).all():
            raise ValueError('Invalid Chronos-2 output')
        # Match TimeRSI's sort_quantiles contract without altering the q0.5 point
        # returned by Chronos-2. Quantile crossings can occur at inference.
        quantiles = np.sort(quantiles, axis=-1)
        return point, quantiles

    def close(self):
        process = getattr(self, 'process', None)
        if process is not None and process.poll() is None:
            try:
                _send(process.stdin, None)
                process.wait(timeout=10)
            except (OSError, EOFError, subprocess.TimeoutExpired):
                process.terminate()
                process.wait(timeout=10)
        if process is not None:
            for stream in (process.stdin, process.stdout):
                if stream is not None:
                    stream.close()
            self.process = None


class TimeRSIChronos2Backend:
    """TimeRSI-native adapter; a whole view is one multivariate Chronos group."""
    def __init__(self, checkpoint):
        panel = Path(os.environ.get('TIMERSI_EIA_PANEL', '/mnt/lyaa/time_series/data/derived/energybench_eia930_load_v1/panel.npz'))
        with np.load(panel, allow_pickle=False) as data:
            self.channel_order = json.loads(str(data['metadata'].item()))['channels']
        if not self.channel_order or len(set(self.channel_order)) != len(self.channel_order):
            raise ValueError('Invalid EIA channel ordering')
        self.forecaster = EiaChronos2(checkpoint)

    @staticmethod
    def _validate(batch):
        contexts = batch['contexts']
        if len(batch.get('item_ids', [])) != len(contexts):
            raise ValueError('Chronos-2 requires an item ID for every series')
        if batch['horizon'] != 24 or not batch['return_quantiles'] or not batch['sort_quantiles']:
            raise ValueError('Unsupported Chronos-2 forecast configuration')
        if not batch['use_symmetric_averaging'] or not batch['make_positive']:
            raise ValueError('Signed or alternative inference flags are unsupported')
        past, future = batch['past_only_covariates'], batch['past_future_covariates']
        if len(contexts) != len(past) or len(contexts) != len(future):
            raise ValueError('Inconsistent batch lengths')
        if any(value is not None for value in past + future):
            raise ValueError('Chronos-2 covariates are not implemented by this adapter')
        for item in contexts:
            x = np.asarray(item)
            if x.ndim != 2 or x.shape != (1, 72) or not np.isfinite(x).all():
                raise ValueError('Each EIA item must contain one finite 72-hour series')
        return contexts

    def predict_many(self, batches):
        batches = list(batches)
        groups = [self._validate(batch) for batch in batches]
        if not any(groups):
            return [[] for _ in groups]
        ids = [name for batch in batches for name in batch['item_ids']]
        if len(ids) != len(self.channel_order) or len(set(ids)) != len(ids) or set(ids) != set(self.channel_order):
            raise ValueError('Chronos-2 requires the complete EIA channel group exactly once')
        lookup = {name: i for i, name in enumerate(ids)}
        order = np.asarray([lookup[name] for name in self.channel_order])
        inverse = np.argsort(order)
        x = np.concatenate([item for group in groups for item in group], axis=0)[order]
        point, quantiles = self.forecaster.forecast(x)
        point, quantiles = point[inverse], quantiles[inverse]
        result = []; start = 0
        for group in groups:
            batch_result = []
            for _ in group:
                batch_result.append(SimpleNamespace(forecast=point[start:start+1], quantiles=quantiles[start:start+1]))
                start += 1
            result.append(batch_result)
        return result

    def predict_batch(self, **batch):
        return self.predict_many([batch])[0]
