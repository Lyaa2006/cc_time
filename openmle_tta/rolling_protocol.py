"""One causal rolling-origin schedule for TTA and forecasting baselines.

Time bounds are half-open. Traffic 72h preserves the legacy origin-boundary
rule; other tasks require the complete target inside the test interval. Decisions happen *before* feedback with an equal
availability timestamp. Thus labels are eligible only when available_at < now.
"""
from __future__ import annotations
from dataclasses import dataclass
from numbers import Integral
import numpy as np
from openmle_tta.online_ledger import timestamp

HORIZONS={'nycbike':(1,24,72),'nyctaxi':(1,24,72),
          'airquality':(6,12,24),'eia930':(24,168)}
ALIASES={'usa_eia':'eia930','eia':'eia930','eia930_load':'eia930'}

def canonical_dataset(dataset):
    name=str(dataset).strip().lower(); name=ALIASES.get(name,name)
    if name not in HORIZONS: raise ValueError(f'unknown dataset {dataset!r}')
    return name

@dataclass(frozen=True)
class RollingProtocol:
    dataset: str
    horizon_hours: int
    def __post_init__(self):
        object.__setattr__(self,'dataset',canonical_dataset(self.dataset))
        if isinstance(self.horizon_hours,bool) or not isinstance(self.horizon_hours,Integral) or self.horizon_hours not in HORIZONS[self.dataset]:
            raise ValueError(f'unsupported horizon {self.horizon_hours} for {self.dataset}')
    @property
    def stride_hours(self):return min(self.horizon_hours,24)
    @property
    def horizon(self):return np.timedelta64(self.horizon_hours,'h')
    @property
    def stride(self):return np.timedelta64(self.stride_hours,'h')
    def metadata(self):
        return {'name':'openmle_tta.continuous.v3','dataset':self.dataset,
                'horizon_hours':self.horizon_hours,'stride_hours':self.stride_hours,
                'target_interval':'[origin, origin + horizon)',
                'label_rule':'available_at < decision_time',
                'test_end':('exclusive origin bound; full target must exist in source'
                            if self.dataset in ('nycbike','nyctaxi') and self.horizon_hours==72
                            else 'exclusive; complete target required')}
    def origins(self, *, test_start, test_end, first_origin=None):
        start=timestamp(test_start);end=timestamp(test_end)
        origin=start if first_origin is None else timestamp(first_origin)
        if start>=end or origin<start:raise ValueError('invalid test or first-origin bounds')
        if origin.astype('datetime64[h]')!=origin:raise ValueError('origin must be aligned to the hour')
        # Preserve the established traffic 3d protocol: origin < test_end,
        # including its last two origins whose targets cross the boundary.
        # replay() verifies that the source actually contains the full target.
        if self.dataset in ('nycbike','nyctaxi') and self.horizon_hours==72:
            last=end-np.timedelta64(1,'ns')
        else:
            last=end-self.horizon
        if origin>last:return np.empty(0,dtype='datetime64[ns]')
        return np.arange(origin,last+np.timedelta64(1,'ns'),self.stride,dtype='datetime64[ns]')


def validate_hourly_grid(times):
    t=np.asarray(times,dtype='datetime64[ns]')
    if t.ndim!=1 or not len(t) or np.isnat(t).any():raise ValueError('timestamps must be a nonempty 1D array')
    if len(t)>1 and not np.all(np.diff(t)==np.timedelta64(1,'h')):raise ValueError('timestamps must be consecutive hours')
    return t
