"""NYCBIKE TimeRSI adapter backed by an isolated TimesFM 3 runtime."""
import os
import subprocess
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from ...timersi_eia_chronos2 import _receive, _send


class NYCBikeTimesFM3Backend:
    def __init__(self, checkpoint):
        root=Path(__file__).resolve().parents[3]
        python=os.environ.get('TIMERSI_TIMESFM3_PYTHON','/mnt/lyaa/time_series/.foundation_envs/timesfm3/bin/python')
        env=dict(os.environ, PYTHONPATH=str(root), HF_HUB_OFFLINE='1')
        device=os.environ.get('TIMERSI_TIMESFM_DEVICE','cuda:0')
        if device!='cuda:0' or not env.get('CUDA_VISIBLE_DEVICES'):raise ValueError('TimesFM 3 requires a selected GPU')
        self.process=subprocess.Popen([python,'-u','-m','openmle_tta.interfaces.nycbike.timesfm3_worker',str(checkpoint)],stdin=subprocess.PIPE,stdout=subprocess.PIPE,env=env)
        self.forecaster=self

    def predict_batch(self, *, contexts, horizon, past_only_covariates, past_future_covariates, return_quantiles, use_symmetric_averaging, make_positive, sort_quantiles):
        if horizon!=24 or not return_quantiles or not sort_quantiles or len(contexts)!=len(past_only_covariates) or len(contexts)!=len(past_future_covariates) or any(x is not None for x in past_only_covariates+past_future_covariates):
            raise ValueError('unsupported NYCBIKE forecast configuration')
        sizes=[]
        for ctx in contexts:
            x=np.asarray(ctx)
            if x.ndim!=2 or x.shape[1]!=2048 or x.shape[0]<1 or not np.isfinite(x).all():raise ValueError('expected finite [series,2048]')
            sizes.append(len(x))
        if not sizes:return []
        _send(self.process.stdin,np.concatenate(contexts,axis=0).astype(np.float32))
        response=_receive(self.process.stdout)
        if not response['ok']:raise RuntimeError(response['error'])
        point=np.asarray(response['point']);quant=np.asarray(response['quantiles'])
        if point.shape!=(sum(sizes),24) or quant.shape!=(sum(sizes),24,9):raise ValueError('unexpected model output')
        out=[];start=0
        for n in sizes:
            out.append(SimpleNamespace(forecast=point[start:start+n],quantiles=quant[start:start+n]));start+=n
        return out

    def close(self):
        if self.process.poll() is None:
            _send(self.process.stdin,None)
            try:self.process.wait(timeout=10)
            except subprocess.TimeoutExpired:self.process.terminate();self.process.wait(timeout=10)
        self.process.stdin.close();self.process.stdout.close()
