"""Local persistent Chronos-2 inference worker (binary private pipe)."""
import importlib.metadata
import os
import sys
import traceback
import numpy as np
from .timersi_eia_chronos2 import _receive, _send


def main():
    original = importlib.metadata.version
    def version(name):
        return '0.36.2' if name.replace('_', '-') == 'huggingface-hub' else original(name)
    importlib.metadata.version = version
    import torch
    from chronos import BaseChronosPipeline
    torch.set_num_threads(4)
    device = os.environ.get('TIMERSI_CHRONOS2_DEVICE', 'cpu')
    dtype = torch.bfloat16 if device.startswith('cuda:') else torch.float32
    model = BaseChronosPipeline.from_pretrained(sys.argv[1], device_map=device, dtype=dtype, local_files_only=True)
    while True:
        try:
            x = _receive(sys.stdin.buffer)
        except EOFError:
            break
        if x is None:
            break
        try:
            x = np.ascontiguousarray(x, dtype=np.float32)
            if x.ndim != 2 or x.shape[1] != 72 or not np.isfinite(x).all():
                raise ValueError('expected finite [series,72]')
            quantiles, point = model.predict_quantiles(inputs=[x], prediction_length=24,
                quantile_levels=[i/10 for i in range(1,10)], batch_size=len(x),
                context_length=72, cross_learning=False)
            q = quantiles[0].detach().float().cpu().numpy()
            p = point[0].detach().float().cpu().numpy()
            _send(sys.stdout.buffer, {'ok': True, 'point': p, 'quantiles': q})
        except Exception:
            _send(sys.stdout.buffer, {'ok': False, 'error': traceback.format_exc()})

if __name__ == '__main__':
    main()
