"""Persistent TimesFM CUDA inference in the forecasting environment."""
import sys
import traceback
from .timersi_eia_chronos2 import _receive, _send
from .timersi_eia_timesfm25 import EiaTimesFM25

def main():
    model = EiaTimesFM25(sys.argv[1], device='cuda:0')
    while True:
        try: x = _receive(sys.stdin.buffer)
        except EOFError: break
        if x is None: break
        try:
            point, quantiles = model.forecast(x)
            _send(sys.stdout.buffer, {'ok': True, 'point': point, 'quantiles': quantiles})
        except Exception:
            _send(sys.stdout.buffer, {'ok': False, 'error': traceback.format_exc()})

if __name__ == '__main__': main()
