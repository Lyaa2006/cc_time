"""Hourly benchmark sources with explicit, pre-test channel selection."""
from __future__ import annotations
from contextlib import ExitStack
from dataclasses import dataclass
import calendar, json, os, re
from pathlib import Path
import numpy as np
from .rolling_protocol import canonical_dataset, validate_hourly_grid

DEFAULT_ROOT=Path(os.environ.get('OPENMLE_TTA_DATA_ROOT','/mnt/lyaa/time_series'))

@dataclass
class Source:
    dataset: str
    times: np.ndarray
    values: object
    test_start: np.datetime64
    test_end: np.datetime64
    channel_ids: tuple
    description: str
    close: object = lambda:None
    inputs: object = None

class AirValues:
    """Lazy HDF5 time slices, preserving actual masks and pollutant axis."""
    def __init__(self,root):
        import h5py
        self.stack=ExitStack(); self.files=[self.stack.enter_context(h5py.File(root/f'aq_compact_{y}.h5','r')) for y in range(2021,2026)]
        self.offsets=np.cumsum([0]+[len(f['values']) for f in self.files]); self.shape=(int(self.offsets[-1]),*self.files[0]['values'].shape[1:])
        stations=self.files[0]['station_ids'][:];pollutants=self.files[0]['params'][:]
        self.pollutants=tuple(x.decode() if isinstance(x,bytes) else str(x) for x in pollutants)
        for f in self.files:
            if f['values'].shape!=f['masks'].shape or f['values'].shape[1:]!=self.shape[1:]:raise ValueError('AirQuality values/masks layout mismatch')
            if not np.array_equal(stations,f['station_ids'][:]) or not np.array_equal(pollutants,f['params'][:]):raise ValueError('AirQuality channel order differs between years')
    def __getitem__(self,key):
        if not isinstance(key,slice) or key.step not in (None,1):raise TypeError('AirQuality requires contiguous time slices')
        start=0 if key.start is None else int(key.start);stop=self.shape[0] if key.stop is None else int(key.stop)
        if start<0 or stop>self.shape[0] or stop<=start:raise IndexError('invalid AirQuality time slice')
        pieces=[]
        for i,f in enumerate(self.files):
            lo=max(start,int(self.offsets[i]));hi=min(stop,int(self.offsets[i+1]))
            if hi<=lo:continue
            sl=slice(lo-int(self.offsets[i]),hi-int(self.offsets[i]));v=np.array(f['values'][sl],dtype=np.float32);m=np.asarray(f['masks'][sl],bool);v[~m]=np.nan;pieces.append(v)
        return np.concatenate(pieces,axis=0)
    def close(self):self.stack.close()


def load_source(dataset,*,root=DEFAULT_ROOT,traffic_roster_path=None):
    name=canonical_dataset(dataset);root=Path(root)
    if name=='airquality':
        panel=AirValues(root/'benchmark/data/AirQualityBench')
        times=np.datetime64('2021-01-01T00','ns')+np.arange(panel.shape[0]).astype('timedelta64[h]')
        # Keep native [station, pollutant] axes. Station IDs are stable within files.
        with __import__('h5py').File(root/'benchmark/data/AirQualityBench/aq_compact_2021.h5','r') as f:
            ids=tuple(str(x) for x in f['station_ids'][:])
        return Source(name,validate_hourly_grid(times),panel,np.datetime64('2025-01-01','ns'),np.datetime64('2026-01-01','ns'),ids,
                      '2025 test; hourly dataset index, native station/pollutant masks',panel.close)
    if name=='eia930':
        with np.load(root/'data/derived/energybench_eia930_load_v1/panel.npz',allow_pickle=False) as z:
            times=validate_hourly_grid(z['times']);values=np.asarray(z['observed_targets'],np.float32);inputs=np.asarray(z['causal_inputs'],np.float32);meta=json.loads(str(z['metadata'].item()))
        if inputs.shape!=values.shape:raise ValueError('EIA inputs and targets differ')
        return Source(name,times,values,np.datetime64('2025-10-01','ns'),times[-1]+np.timedelta64(1,'h'),tuple(meta['channels']),
                      'EnergyBench fresh test, bounded by local observed data; official causal_inputs and masked observed targets',inputs=inputs)
    folder='nycbike' if name=='nycbike' else 'NYCtaxi'
    directory=root/'benchmark/data/Traffic-Demand-Bench/datasets/demand'/folder
    files=[]
    for path in directory.glob('*.npy'):
        if '副本' in path.name or 'copy' in path.name.lower():continue
        match=re.search(r'(20\d{2})[-_]?(\d{2})$',path.stem)
        if match:files.append(((int(match.group(1)),int(match.group(2))),path))
    if not files:raise FileNotFoundError(f'no monthly traffic files in {directory}')
    arrays=[];stamps=[]
    for (year,month),path in sorted(files):
        raw=np.load(path,allow_pickle=False);days=calendar.monthrange(year,month)[1]
        if raw.ndim==4:
            steps=int(raw.shape[2]);days=min(int(raw.shape[1]),days)
            if steps not in (24,48) or raw.shape[-1]!=2:raise ValueError(f'unexpected traffic dimensions in {path}')
            values=np.asarray(raw[:,:days,:,0],np.float32).reshape(raw.shape[0],-1).T
            if steps==48:values=values[:len(values)//2*2].reshape(-1,2,values.shape[1]).sum(axis=1)
        elif raw.ndim==3 and raw.shape[-1]==2:
            values=np.asarray(raw[:days*24,:,0],np.float32)
        else:raise ValueError(f'unexpected traffic dimensions in {path}')
        start=np.datetime64(f'{year:04d}-{month:02d}-01T00','ns')
        stamps.append(start+np.arange(len(values)).astype('timedelta64[h]'));arrays.append(values)
    times=np.concatenate(stamps);values=np.concatenate(arrays,axis=0)
    if len(times)<1 or np.isnat(times).any() or (len(times)>1 and not np.all(np.diff(times)>np.timedelta64(0,'ns'))):
        raise ValueError('traffic timestamps must be strictly increasing')
    # Restore the exact fixed setting-A channel order used by the existing
    # test prediction caches. These published indices were originally chosen
    # from the test-period mean; the provenance is documented explicitly.
    roster_path=(Path(traffic_roster_path) if traffic_roster_path is not None else
                 Path(__file__).with_name('traffic_setting_a_roster.json'))
    roster=json.loads(roster_path.read_text());ids=np.asarray(roster['nodes'][name],dtype=np.int64)
    if ids.ndim!=1 or not len(ids) or np.any(ids<0) or np.any(ids>=values.shape[1]) or len(np.unique(ids))!=len(ids):
        raise ValueError('traffic roster does not match source dimensions')
    # Preserve the benchmark loader's treatment of data-level NaNs. Entire
    # absent timestamps are inserted as NaN below rather than collapsing time.
    values=np.nan_to_num(values,nan=0.0)
    values=values[:,ids]
    grid=np.arange(times[0],times[-1]+np.timedelta64(1,'h'),np.timedelta64(1,'h'),dtype='datetime64[ns]')
    positions=np.searchsorted(grid,times)
    if np.any(positions>=len(grid)) or not np.array_equal(grid[positions],times):raise ValueError('traffic timestamps not on hourly grid')
    if len(grid)!=len(times):
        expanded=np.full((len(grid),len(ids)),np.nan,np.float32);expanded[positions]=values;values=expanded
    return Source(name,validate_hourly_grid(grid),values,np.datetime64('2025-07-01','ns'),np.datetime64('2026-01-01','ns'),tuple(map(int,ids)),
                  'Traffic setting A; fixed legacy test-selected roster and data-level zero-fill; missing whole timestamps inserted as NaN')
