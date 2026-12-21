"""Stream frozen per-channel Chronos-2 forecasts with their raw observed history."""
from __future__ import annotations
from contextlib import ExitStack
from dataclasses import dataclass
import json, os, re, sys
from pathlib import Path
import numpy as np
from trigger_tls.data import SOURCE, CACHE, REPO

@dataclass
class ForecastRecord:
    cutoff_ns: int
    history_end_ns: int
    target_end_ns: int
    history: np.ndarray       # [8H, C], NaN for missing
    forecast: np.ndarray      # [H, C], pre-adaptation frozen prediction
    target: np.ndarray        # [H, C], revealed after target_end


def iter_cache(benchmark: str, *, limit=None, max_channels=None, cache_path=None):
    if benchmark == 'airquality':
        yield from _air(limit=limit,max_channels=max_channels);return
    if benchmark not in CACHE: raise ValueError('unknown benchmark')
    with np.load(cache_path if cache_path is not None else SOURCE/CACHE[benchmark],allow_pickle=False) as z:
        origin=np.asarray(z['starts' if benchmark=='nycbike' else 'origins'],np.int64)
        predictions=np.asarray(z['predictions'],np.float32)
        meta=json.loads(str(z['metadata'].item()))
    if benchmark=='eia930':
        with np.load(SOURCE/'data/derived/energybench_eia930_load_v1/panel.npz',allow_pickle=False) as z:
            values=np.asarray(z['observed_targets'],np.float32);times=np.asarray(z['times'],dtype='datetime64[ns]')
            channels=json.loads(str(z['metadata'].item()))['channels']
        if channels!=meta['balancing_authorities']: raise ValueError('EIA channel order mismatch')
    else:
        os.environ.setdefault('TRAFFIC_DATASET_ROOT',str(SOURCE/'benchmark/data/Traffic-Demand-Bench/datasets'))
        sys.path.insert(0,str(REPO/'benchmark/data/Traffic-Demand-Bench'))
        from eval_tsfm.data import load_dataset
        from eval_tsfm.protocol import apply_setting
        apply_setting('A');ds=load_dataset(benchmark.upper());ids=np.asarray(meta['active_node_indices'],int)
        values=np.asarray(ds.data[:,ids],np.float32);times=np.asarray(ds.times,dtype='datetime64[ns]')
    if predictions.ndim!=3 or predictions.shape[1]!=values.shape[1] or predictions.shape[2]!=24:
        raise ValueError('unexpected cache layout')
    if max_channels is not None: values=values[:,:max_channels];predictions=predictions[:,:max_channels]
    produced=0
    for i,o in enumerate(origin):
        if o<192 or o+24>len(values):continue
        t=times[o]; history_times=times[o-192:o+24]
        if not np.all(np.diff(history_times)==np.timedelta64(1,'h')):raise ValueError('non-hourly data')
        yield ForecastRecord(int(t.astype('int64')),int(times[o-1].astype('int64')),
                             int((t+np.timedelta64(24,'h')).astype('int64')),
                             values[o-192:o].copy(),predictions[i].T.copy(),values[o:o+24].copy())
        produced+=1
        if limit is not None and produced>=limit:return


def _air(*,limit=None,max_channels=None):
    import h5py
    cache=SOURCE/'outputs/airquality_train_trajectory_cache_h24_v1/chronos2'
    schedule=json.loads((cache/'schedule.json').read_text()); stations=int(schedule['stations']); pollutants=int(schedule['pollutants'])
    paths=sorted((cache/'chunks').glob('*.npz')); groups={}
    for path in paths:
        m=re.fullmatch(r'o(\d+)_(\d+)_s(\d+)_(\d+)\.npz',path.name)
        if m:
            a,b,c,d=map(int,m.groups());groups.setdefault((a,b),[]).append((c,d,path))
    with ExitStack() as stack:
        files=[stack.enter_context(h5py.File(SOURCE/f'benchmark/data/AirQualityBench/aq_compact_{year}.h5','r')) for year in schedule['years']]
        offsets=np.cumsum([0]+[len(f['values']) for f in files])
        def read(start,stop):
            parts=[]
            for k,f in enumerate(files):
                lo=max(start,int(offsets[k]));hi=min(stop,int(offsets[k+1]))
                if hi<=lo:continue
                sl=slice(lo-int(offsets[k]),hi-int(offsets[k])); values=np.asarray(f['values'][sl],np.float32);mask=np.asarray(f['masks'][sl],bool)
                values[~mask]=np.nan;parts.append(values.reshape(hi-lo,stations*pollutants))
            if sum(len(p) for p in parts)!=stop-start: raise ValueError('AirQuality history outside stored years')
            return np.concatenate(parts,axis=0)
        produced=0
        for (first,last),shards in sorted(groups.items()):
            pred=np.empty((last-first,stations,pollutants,24),np.float32);covered=0; origins=None
            for start,end,path in sorted(shards):
                if start!=covered:raise ValueError('missing or overlapping AirQuality shards')
                with np.load(path,allow_pickle=False) as z:
                    if not np.array_equal(z['station_indices'],np.arange(start,end)):raise ValueError('station order mismatch')
                    if origins is None:origins=np.asarray(z['origins'],np.int64)
                    elif not np.array_equal(origins,z['origins']):raise ValueError('origin mismatch')
                    pred[:,start:end]=z['predictions']
                covered=end
            if covered!=stations:raise ValueError('incomplete AirQuality shards')
            for j,o in enumerate(origins):
                if o<192:continue
                t=np.datetime64('2021-01-01T00','ns')+np.timedelta64(int(o),'h'); data=read(int(o)-192,int(o)+24)
                forecast=pred[j].reshape(stations*pollutants,24).T
                if max_channels is not None:data=data[:,:max_channels];forecast=forecast[:,:max_channels]
                yield ForecastRecord(int(t.astype('int64')),int((t-np.timedelta64(1,'h')).astype('int64')),
                  int((t+np.timedelta64(24,'h')).astype('int64')),data[:192].copy(),forecast.copy(),data[192:].copy())
                produced+=1
                if limit is not None and produced>=limit:return
