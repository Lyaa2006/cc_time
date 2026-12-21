"""Score continuous EIA trajectories using the original local evaluator metrics."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
from .rolling_data import DEFAULT_ROOT


def original_metrics(predictions, targets, masks, train_std, seasonal_scale):
    """Original physical and normalized metrics; arrays [origin,channel,horizon]."""
    p=np.asarray(predictions);y=np.asarray(targets);mask=np.asarray(masks,dtype=bool)
    if p.shape!=y.shape or mask.shape!=y.shape or p.ndim!=3:raise ValueError('expected [origin,channel,horizon] arrays')
    std=np.asarray(train_std,np.float64);seasonal=np.asarray(seasonal_scale,np.float64)
    if std.shape!=(p.shape[1],) or seasonal.shape!=std.shape or np.any(std<=0) or np.any(seasonal<=0):raise ValueError('invalid EIA scales')
    if not np.isfinite(std).all() or not np.isfinite(seasonal).all():raise ValueError('nonfinite EIA scales')
    total=0;missing=0;absolute=squared=normalized_abs=normalized_sq=seasonal_abs=0.
    for i in range(len(p)):
        prediction=np.asarray(p[i],np.float64);target=np.asarray(y[i],np.float64);observed=np.isfinite(target)
        if not np.array_equal(mask[i],observed):raise ValueError('EIA mask differs from finite targets')
        if not np.isfinite(prediction).all():raise ValueError('nonfinite prediction')
        error=prediction-target;scale=np.broadcast_to(std[:,None],target.shape);s=np.broadcast_to(seasonal[:,None],target.shape)
        e=error[observed];n=e/scale[observed]
        total+=int(observed.sum());missing+=int((~observed).sum())
        absolute+=float(np.abs(e).sum());squared+=float(np.square(e).sum())
        normalized_abs+=float(np.abs(n).sum());normalized_sq+=float(np.square(n).sum())
        seasonal_abs+=float(np.abs(e/s[observed]).sum())
    if not total:raise ValueError('no observed test targets')
    return {'scored_points':total,'missing_target_points':missing,'test_mse_raw':squared/total,
            'test_mae_raw':absolute/total,'test_nMSE_train_std':normalized_sq/total,
            'test_nMAE_train_std':normalized_abs/total,'test_MASE_daily_naive_train':seasonal_abs/total}


def evaluate(directory,*,root=DEFAULT_ROOT):
    directory=Path(directory);meta=json.loads((directory/'metadata.json').read_text())
    if meta.get('status')!='complete' or meta.get('dataset_id')!='eia930':raise ValueError('requires complete EIA trajectory')
    panel=Path(root)/'data/derived/energybench_eia930_load_v1/panel.npz'
    with np.load(panel,allow_pickle=False) as z:
        times=np.asarray(z['times'],dtype='datetime64[ns]');causal=np.asarray(z['causal_inputs'],np.float32)
        panel_meta=json.loads(str(z['metadata'].item()))
    if list(meta['channel_ids'])!=panel_meta['channels']:raise ValueError('EIA channel order differs from panel')
    train_end=int(np.searchsorted(times,np.datetime64('2025-10-01T00:00:00','ns'),side='left'))
    train=causal[:train_end].astype(np.float64)
    std=np.maximum(train.std(axis=0),1e-6)
    seasonal=np.maximum(np.abs(train[24:]-train[:-24]).mean(axis=0),1e-6)
    result=original_metrics(np.load(directory/'predictions.npy',mmap_mode='r'),np.load(directory/'targets.npy',mmap_mode='r'),
                            np.load(directory/'valid_mask.npy',mmap_mode='r'),std,seasonal)
    return {'dataset':'eia930_load','model':meta['model_id'],'test_windows':meta['origin_count'],
            'horizon_steps':meta['rolling']['horizon_hours'],'origin_stride_steps':meta['rolling']['stride_hours'],
            'test_start':meta['test_start'],'test_end_exclusive':meta['test_end_exclusive'],
            'metric_source':'evaluate_energybench_eia930_official.py; pre-fresh training scales',**result}

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('directory',type=Path);p.add_argument('--root',type=Path,default=DEFAULT_ROOT)
    args=p.parse_args();result=evaluate(args.directory,root=args.root)
    destination=args.directory/'metrics_original.json';temp=destination.with_suffix('.json.tmp')
    temp.write_text(json.dumps(result,indent=2)+'\n');temp.replace(destination)
    print(json.dumps(result,indent=2))
if __name__=='__main__':main()
