"""NYCBIKE TimesFM 3 training cache and independent FEV research interface."""
from pathlib import Path
import json
import os
import numpy as np
from ...rolling_data import load_source
from ...online_ledger import ForecastLedger
from ..panel import Panel
from ..backbones import checkpoint_for

ROOT = Path(__file__).resolve().parents[3]
CACHE = Path(os.environ.get('OPENMLE_NYCBIKE_TIMESFM3_TRAIN_CACHE',
    '/mnt/lyaa/openmle_tta/outputs/timesfm3_continuous_v3_1day_20261220/train/nycbike/h24/timesfm3_context2048'))
TRAIN_END = np.datetime64('2025-06-01', 'ns')
CONTEXT = 2048


def load_panel():
    source = load_source('nycbike')
    try:
        values = np.asarray(source.values, np.float32)
        # Preserve missing values: research-task construction rejects histories
        # requiring per-window filling until that path is implemented.
        return Panel(source.times.copy(), values.copy(), values.copy(), list(map(str, source.channel_ids)))
    finally:
        source.close()


def load_train_ledger(backbone):
    if backbone != 'timesfm3':
        raise ValueError('NYCBIKE adapter requires timesfm3')
    meta = json.loads((CACHE/'metadata.json').read_text())
    if meta.get('status') != 'complete' or meta.get('dataset_id') != 'nycbike' or meta.get('context_hours') != CONTEXT or meta.get('horizon_hours') != 24:
        raise ValueError('invalid NYCBIKE train cache metadata')
    issue = np.load(CACHE/'issue_times.npy', allow_pickle=False).astype('datetime64[ns]')
    available = np.load(CACHE/'label_available_at.npy', allow_pickle=False).astype('datetime64[ns]')
    prediction = np.load(CACHE/'predictions.npy', mmap_mode='r', allow_pickle=False)
    targets = np.load(CACHE/'targets.npy', mmap_mode='r', allow_pickle=False)
    mask = np.load(CACHE/'valid_mask.npy', mmap_mode='r', allow_pickle=False)
    if (prediction.shape != (len(issue),len(meta['channel_ids']),24) or targets.shape != prediction.shape or mask.shape != prediction.shape or not np.array_equal(mask,np.isfinite(targets)) or not np.all(np.diff(issue)==np.timedelta64(1,'D')) or np.any(issue>=TRAIN_END) or not np.array_equal(available,issue+np.timedelta64(24,'h'))):
        raise ValueError('invalid NYCBIKE train arrays or schedule')
    ledger = ForecastLedger(prediction,targets,issue,available,dataset_id='nycbike',model_id='timesfm3',layout_id='nycbike-train-h24',frequency_seconds=3600,protocol='nycbike-train',valid_mask=mask,protocol_options={'availability_order':'strict_before'})
    return ledger, {'checkpoint':str(checkpoint_for(backbone)), 'checkpoint_provenance':'recorded sha256 '+meta['checkpoint_sha256'], 'channel_ids':meta['channel_ids']}


def make_research_task(panel, cutoff, backbone, destination):
    import pyarrow as pa
    import pyarrow.parquet as pq
    import fev
    if backbone != 'timesfm3': raise ValueError('unsupported backbone')
    times, raw, channels = panel.times,panel.observed,panel.channels
    cutoff=np.datetime64(cutoff,'ns'); origin=int(np.searchsorted(times,cutoff))
    start,stop=origin-(CONTEXT+8*24),origin+24
    if start<0 or stop>len(times) or times[origin]!=cutoff or not np.all(np.diff(times[start:stop])==np.timedelta64(1,'h')):
        raise ValueError('insufficient aligned NYCBIKE history')
    # The only missing traffic timestamps have NaN targets. FEV contexts must
    # match cache preprocessing; missing contexts are rejected here because a
    # single fill over overlapping windows is not generally equivalent.
    if not np.isfinite(raw[start:origin]).all():
        raise ValueError('research histories include absent timestamps; per-window fill required')
    scale_end=cutoff-np.timedelta64(8,'D'); prior=raw[:np.searchsorted(times,scale_end)].astype(np.float64)
    scales=np.nanstd(prior,axis=0);scales=np.maximum(scales,1e-6)
    if not np.isfinite(scales).all():raise ValueError('invalid channel scales')
    table=pa.table({'id':pa.array(channels,type=pa.string()),'timestamp':pa.array([times[start:stop] for _ in channels],type=pa.list_(pa.timestamp('ns'))),'target':pa.array([raw[start:stop,j] for j in range(len(channels))],type=pa.list_(pa.float32())),'causal_input':pa.array([raw[start:stop,j] for j in range(len(channels))],type=pa.list_(pa.float32()))})
    pq.write_table(table,destination)
    task=fev.Task(dataset_path=str(destination),task_name='nycbike_train_timesfm3',initial_cutoff=origin-start,horizon=24,num_windows=1,min_context_length=CONTEXT,max_context_length=CONTEXT,seasonality=24,target='target',past_dynamic_columns=['causal_input'],quantile_levels=[i/10 for i in range(1,10)],eval_metric='MASE',extra_metrics=[],task_description='Hourly NYC bicycle demand by fixed benchmark node; independent univariate TimesFM 3 forecasts.',column_descriptions={'target':'Hourly bike inflow count','causal_input':'Observed past bike inflow count'})
    return task,dict(zip(channels,scales.tolist())),scale_end,start
