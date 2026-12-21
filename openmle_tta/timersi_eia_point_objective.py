"""EIA point metrics with frozen per-channel scales and equal relative weights."""
import numpy as np

def point_errors(point, truth, scales):
    p=np.asarray(point,dtype=np.float64); y=np.asarray(truth,dtype=np.float64)
    s=np.asarray(scales,dtype=np.float64)
    if p.shape!=y.shape or p.ndim!=3 or p.shape[2]!=1 or s.shape!=(p.shape[0],):raise ValueError('bad point, target or scale shape')
    if not np.isfinite(p).all() or not np.isfinite(s).all() or np.any(s<=0):raise ValueError('bad prediction or scale')
    mask=np.isfinite(y); errors=(p-y)/s[:,None,None]; n=int(mask.sum())
    if not n:raise ValueError('no valid observations')
    return {'nMAE':float(np.abs(errors[mask]).mean()),'nMSE':float(np.square(errors[mask]).mean()),'count':n}

def aggregate(rows):
    total=sum(r['count'] for r in rows)
    if not total:raise ValueError('empty evaluation')
    return {k:sum(r[k]*r['count'] for r in rows)/total for k in ('nMAE','nMSE')}

def channel_errors(point, truth, scales, ids):
    """Per-channel normalized errors, including channels with no finite labels."""
    p=np.asarray(point); y=np.asarray(truth); scales=np.asarray(scales)
    if len(ids)!=len(p) or len(set(map(str,ids)))!=len(ids):
        raise ValueError('channel IDs must be unique and match the forecast')
    result={}
    for i, name in enumerate(ids):
        count=int(np.isfinite(y[i]).sum())
        result[str(name)]=point_errors(p[i:i+1],y[i:i+1],scales[i:i+1]) if count else {'nMAE':None,'nMSE':None,'count':0}
    return result

def aggregate_channels(rows):
    ids={key for row in rows for key in row}
    result={}
    for name in sorted(ids):
        eligible=[row[name] for row in rows if name in row and row[name]['count']]
        result[name]=aggregate(eligible) | {'count':sum(item['count'] for item in eligible)} if eligible else {'nMAE':None,'nMSE':None,'count':0}
    return result

def objective(metrics,raw):
    if any(not np.isfinite(raw[k]) or raw[k]<=0 for k in ('nMAE','nMSE')):raise ValueError('invalid raw baseline')
    return .5*(metrics['nMAE']/raw['nMAE']+metrics['nMSE']/raw['nMSE'])
