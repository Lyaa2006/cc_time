"""Persist stateful TimeRSI candidate forecasts across ordered origins."""
from __future__ import annotations
import json
import hashlib
import pickle
import os
import tempfile
from pathlib import Path
import numpy as np
from timersi_u1.core import Forecast, program_identity


class PersistentPipelineRunner:
    """A single-writer runner for one immutable candidate and one dataset scope.

    Predict callbacks execute in TimeRSI's isolated process. State is JSON data,
    not executable pickles. Successful prediction+state are committed together;
    an exact repeat of the last origin returns the saved forecast without updating
    twice. Input/backbone/ledger identity is the caller's explicit scope key.
    """
    def __init__(self, directory, bank, program_name, tools, history_provider, *, scope):
        if not isinstance(scope, str) or not scope:
            raise ValueError('a stable dataset/backbone/protocol scope is required')
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.path = self.directory / 'online_state.json'
        self.bank, self.name, self.tools, self.history = bank, program_name, tools, history_provider
        spec = bank.records[program_name]
        if spec['kind'] != 'code':
            raise ValueError('online state currently supports one code candidate')
        self.identity = program_identity(spec['code'], spec.get('files'))
        self.scope = scope

    def step(self, view):
        times = [np.datetime64(it['timestamps'][it['y'].shape[1]], 'ns') for it in view.items]
        if not times or any(np.isnat(t) or t != times[0] for t in times):
            raise ValueError('expected one common forecast origin')
        origin = times[0]
        input_hash = hashlib.sha256(pickle.dumps(view, protocol=5)).hexdigest()
        previous = json.loads(self.path.read_text()) if self.path.exists() else None
        if previous:
            if previous['identity'] != self.identity or previous['scope'] != self.scope:
                raise ValueError('online state belongs to a different candidate or scope')
            last = np.datetime64(previous['origin'], 'ns')
            if origin < last: raise ValueError('cannot replay an earlier origin into committed state')
            if origin == last:
                if previous.get('input_hash') != input_hash:
                    raise ValueError('repeated origin has different input; use a fresh state directory')
                return Forecast(np.asarray(previous['point']), np.asarray(previous['quantiles'])).validate()
        state = None if previous is None else previous['state']
        marker = {'source': '__online_state__', 'state': state}
        memory = self.history.visible(view) + [marker]
        forecast = self.bank.predict(self.name, view, self.tools, memory, {}).validate()
        next_state = marker.get('next_state', state)
        payload = {'identity': self.identity, 'scope': self.scope, 'origin': str(origin),
                   'state': next_state, 'input_hash': input_hash, 'point': forecast.point.tolist(), 'quantiles': forecast.quantiles.tolist()}
        encoded = json.dumps(payload, allow_nan=False, separators=(',', ':'))
        if len(encoded.encode()) > 20_000_000: raise ValueError('state and forecast exceed 20 MB')
        fd, temp = tempfile.mkstemp(prefix='.online-', dir=str(self.directory))
        try:
            with os.fdopen(fd, 'w') as stream:
                stream.write(encoded)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temp, self.path)
        finally:
            if os.path.exists(temp): os.unlink(temp)
        return forecast
