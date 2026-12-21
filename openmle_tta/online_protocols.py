"""Extensible dataset metric adapters for online TTA search."""
from __future__ import annotations

import importlib
import numpy as np


class MetricProtocol:
    """Default aggregate pointwise MAE; accepts arbitrary non-time dimensions."""
    def __init__(self, options=None):
        self.options = dict(options or {})

    def score(self, prediction, target, mask):
        p = np.asarray(prediction, dtype=np.float64)
        y = np.asarray(target, dtype=np.float64)
        m = np.asarray(mask, dtype=bool) & np.isfinite(y)
        if p.shape != y.shape or m.shape != y.shape or not np.isfinite(p).all() or not m.any():
            raise ValueError('invalid prediction, target or empty scoring mask')
        e = p-y; a = np.abs(e[m]); mse = float(np.mean(e[m]**2))
        return {'mae':float(np.mean(a)), 'mse':mse, 'rmse':float(np.sqrt(mse)), 'count':int(m.sum())}


class TrafficProtocol(MetricProtocol):
    def score(self, prediction, target, mask):
        r = super().score(prediction,target,mask)
        p=np.asarray(prediction,dtype=np.float64); y=np.asarray(target,dtype=np.float64)
        m=np.asarray(mask,dtype=bool)&np.isfinite(y)&(np.abs(y)>1e-4)
        r['mape_percent']=float(np.mean(np.abs((p[m]-y[m])/y[m]))*100) if m.any() else None
        return r


class AirQualityProtocol(MetricProtocol):
    def score(self, prediction, target, mask):
        r=super().score(prediction,target,mask)
        p=np.asarray(prediction,dtype=np.float64);y=np.asarray(target,dtype=np.float64)
        m=np.asarray(mask,dtype=bool)&np.isfinite(y)
        r['mape']=float(np.mean(np.abs(p[m]-y[m])/(np.abs(y[m])+0.1)))
        axis=int(self.options.get('pollutant_axis', -2)) % p.ndim
        names=self.options.get('pollutants',['pm25','pm10','no2','o3','so2','co'])
        if p.shape[axis]!=len(names):raise ValueError('pollutant axis does not match labels')
        r['per_pollutant']={}
        for i,name in enumerate(names):
            pp=np.take(p,i,axis=axis);yy=np.take(y,i,axis=axis);mm=np.take(m,i,axis=axis)
            if mm.any():
                metric=super().score(pp,yy,mm)
                metric['mape']=float(np.mean(np.abs(pp[mm]-yy[mm])/(np.abs(yy[mm])+0.1)))
                r['per_pollutant'][name]=metric
            else:r['per_pollutant'][name]=None
        return r


class EIAProtocol(MetricProtocol):
    def score(self, prediction, target, mask):
        r=super().score(prediction,target,mask)
        p=np.asarray(prediction,dtype=np.float64);y=np.asarray(target,dtype=np.float64)
        m=np.asarray(mask,dtype=bool)&np.isfinite(y)
        # Scale may be scalar or broadcastable to [channel,...,horizon].
        for name,key,squared in [('nmae_train_std','train_std',False),('nmse_train_std','train_std',True),
                                 ('mase_daily_naive','seasonal_scale',False)]:
            if key not in self.options:continue
            scale=np.asarray(self.options[key],dtype=np.float64)
            if scale.ndim==1 and y.ndim==3 and scale.shape[0]==y.shape[1]:
                scale=scale[None,:,None]
            scale=np.broadcast_to(scale,y.shape)
            if not np.all(np.isfinite(scale)) or np.any(scale<=0):raise ValueError('metric scales must be positive and finite')
            error=np.abs((p-y)[m]/scale[m]);r[name]=float(np.mean(error**2 if squared else error))
        return r


PROTOCOLS={'mae':MetricProtocol,'traffic':TrafficProtocol,'airquality':AirQualityProtocol,'eia930':EIAProtocol}


def load_protocol(name,options=None):
    """Load a built-in adapter or an explicit module:factory returning score()."""
    if name in PROTOCOLS:return PROTOCOLS[name](options)
    if ':' not in name:raise ValueError(f'unknown protocol {name!r}')
    module, factory = name.split(':',1)
    protocol=getattr(importlib.import_module(module),factory)(dict(options or {}))
    if not callable(getattr(protocol,'score',None)):raise TypeError('metric adapter must implement score(prediction, target, mask)')
    return protocol
