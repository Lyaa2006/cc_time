"""Local worker matching the frozen TimesFM 3 NYCBIKE cache inference settings."""
import contextlib,sys,traceback
import numpy as np
from ...timersi_eia_chronos2 import _send,_receive

def main():
    import torch
    from timesfm3 import ModelConfig,TimesFM3Evaluator
    torch.set_num_threads(2)
    if not torch.cuda.is_available() or torch.cuda.device_count()!=1:raise RuntimeError('TimesFM 3 worker requires exactly one visible GPU')
    with contextlib.redirect_stdout(sys.stderr):
        model=TimesFM3Evaluator(ModelConfig(checkpoint_path=sys.argv[1],device='cuda:0',per_core_batch_size=8,local_files_only=True))
    while True:
        try:x=_receive(sys.stdin.buffer)
        except EOFError:break
        if x is None:break
        try:
            x=np.asarray(x,np.float32)
            if x.ndim!=2 or x.shape[1]!=2048 or not np.isfinite(x).all():raise ValueError('invalid context')
            with contextlib.redirect_stdout(sys.stderr):
                r=list(model.predict_batch(list(x),horizon=24,return_quantiles=True,use_symmetric_averaging=False))
            _send(sys.stdout.buffer,{'ok':True,'point':np.stack([v.forecast for v in r]),'quantiles':np.stack([v.quantiles for v in r])})
        except Exception:_send(sys.stdout.buffer,{'ok':False,'error':traceback.format_exc()})

if __name__=='__main__':main()
