"""Candidate process entrypoint; only supplied context and numeric native RPC exist."""
import json
import os
import pickle
import sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from .isolation_wire import call
from .tools import Tools
from .program import load_program

class NumericBackend:
    def predict_batch(self, **kwargs):
        outputs=call('/broker/native.sock',kwargs)
        return [SimpleNamespace(forecast=p,quantiles=q) for p,q in outputs]

class JointNumericBackend(NumericBackend):
    def predict_many(self, batches):
        outputs=call('/broker/native.sock', {'batches':list(batches)})
        return [[SimpleNamespace(forecast=p,quantiles=q) for p,q in group]
                for group in outputs]

def main():
    root=Path(sys.argv[1])
    # This input is written by the trusted evaluator; nothing pickled returns to it.
    with (root/'context.pkl').open('rb') as stream: context=pickle.load(stream)
    program=json.loads((root/'program.json').read_text())
    backend=JointNumericBackend() if os.environ.get('TIMERSI_EIA_BACKBONE') == 'chronos2' else NumericBackend()
    tools=Tools('resident-foundation-model','cpu',root/'native',backend=backend)
    with tools.record_native_calls() as records:
        entry = load_program(program['code'],program.get('files'))
        if context.get('online_enabled') and callable(entry.get('predict_online')):
            result, state = entry['predict_online'](context['view'], tools, context['memory'], context.get('online_state'))
            encoded = json.dumps(state, allow_nan=False, separators=(',', ':'))
            if len(encoded.encode('utf-8')) > 10_000_000: raise ValueError('online state exceeds 10 MB')
            (root/'online-state.json').write_text(encoded)
        else:
            result = entry['predict'](context['view'],tools,context['memory'])
    result.validate()
    np.savez_compressed(root/'forecast.npz',point=result.point,quantiles=result.quantiles)
    (root/'native-records.json').write_text(json.dumps(dict(records=records,calls=tools.calls,hits=tools.hits)))

if __name__=='__main__':main()
