"""Historical and test forecast ledger adapter for EIA probe experiments."""
import json
import os
from pathlib import Path
import numpy as np
from ...online_ledger import ForecastLedger
from .datasets import load_panel

ROOT = Path(__file__).resolve().parents[3]
HISTORY = Path(os.environ.get('OPENMLE_TRAIN_CACHE_ROOT', '/mnt/lyaa/time_series/outputs/eia930_load_chronos2_train_rollout_cache_v1')) / 'chronos2.npz'
TEST = Path(os.environ.get('OPENMLE_TEST_TRAJECTORY_ROOT', str(ROOT / 'outputs/eia930_continuous_v3_20261204/h24'))) / 'chronos2'
START = np.datetime64('2025-10-01T00', 'ns')

def load_inputs(backbone='chronos2'):
    if backbone not in ('chronos2','timesfm25'):raise ValueError('unsupported backbone')
    test_path=TEST.parent/backbone
    history=HISTORY if backbone=='chronos2' else HISTORY.parent/'timesfm25/timesfm25.npz'
    meta=json.loads((test_path/'metadata.json').read_text())
    if meta.get('status')!='complete' or meta.get('model_id')!=backbone or meta.get('context_hours')!=72:raise ValueError('unexpected test trajectory')
    panel = load_panel()
    times, values, causal = panel.times, panel.observed, panel.causal
    pm = {'channels': panel.channels}
    with np.load(history,allow_pickle=False) as z:
        idx=np.asarray(z['origins'],int); hp=np.asarray(z['predictions'],np.float32); hm=json.loads(str(z['metadata'].item()))
    if pm['channels']!=meta['channel_ids'] or hm['balancing_authorities']!=pm['channels'] or hm['context']!=72 or hm['horizon']!=24:raise ValueError('historical cache metadata mismatch')
    if not np.all(np.diff(times)==np.timedelta64(1,'h')) or not np.all(np.diff(idx)==24):raise ValueError('noncontinuous inputs')
    htime=times[idx]; ty=np.stack([values[i:i+24].T for i in idx])
    test=ForecastLedger.from_directory(test_path)
    expected=START+np.arange(335)*np.timedelta64(1,'D')
    if test.horizon!=24 or not np.array_equal(test.issue_times,expected) or test.protocol_options.get('availability_order')!='strict_before':raise ValueError('test grid mismatch')
    ti=np.searchsorted(times,test.issue_times)
    if not np.array_equal(times[ti],test.issue_times):raise ValueError('test origin missing from panel')
    expected_targets=np.stack([values[i:i+24].T for i in ti])
    if not np.array_equal(expected_targets,test.targets,equal_nan=True) or not np.array_equal(test.valid_mask,np.isfinite(expected_targets)):raise ValueError('test target mismatch')
    if htime[-1]+np.timedelta64(1,'D')!=test.issue_times[0]:raise ValueError('history/test discontinuity')
    predictions=np.concatenate([hp,test.predictions]); targets=np.concatenate([ty,test.targets]); issue=np.concatenate([htime,test.issue_times])
    ledger=ForecastLedger(predictions,targets,issue,issue+np.timedelta64(24,'h'),dataset_id='eia930',model_id=backbone,layout_id=meta['layout_id'],frequency_seconds=3600,protocol='eia930',protocol_options={'availability_order':'strict_before'})
    end=np.searchsorted(times,START); train=causal[:end].astype(np.float64)
    std=np.maximum(train.std(axis=0),1e-6); seasonal=np.maximum(np.abs(train[24:]-train[:-24]).mean(axis=0),1e-6)
    return ledger,len(hp),meta,std,seasonal
