"""Versioned event statistics over observations and matured forecast residuals."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np

@dataclass(frozen=True)
class StatisticsConfig:
    recent: int = 7
    reference: int = 28
    min_recent: int = 5
    min_reference: int = 20
    period: int | None = None
    include_missing_ratio: bool = False
    include_zero_ratio: bool = False
    include_affected_fraction: bool = False
    affected_error_ratio: float = 1.2
    min_scale: float = 1e-8
    def __post_init__(self):
        if not (2 <= self.min_recent <= self.recent and 2 <= self.min_reference <= self.reference):
            raise ValueError('invalid window or minimum support')
        if self.period is not None and self.period < 2: raise ValueError('period must be at least 2')
        if not np.isfinite(self.min_scale) or self.min_scale <= 0 or not np.isfinite(self.affected_error_ratio) or self.affected_error_ratio <= 0:
            raise ValueError('thresholds must be finite and positive')


def _summary(vals):
    a = np.asarray(vals, float); a = a[np.isfinite(a)]
    return {'median': float(np.median(a)) if len(a) else None,
            'p25': float(np.quantile(a, .25)) if len(a) else None,
            'p75': float(np.quantile(a, .75)) if len(a) else None, 'valid_channels': int(len(a))}


def diagnose(*, observations, predictions, targets, observation_times, issue_times,
             label_available_at, cutoff, observation_mask=None, target_mask=None,
             config=StatisticsConfig()):
    """Inputs: observations [time,channel], predictions/targets [origin,channel,lead].

    Observations are supplied as completed, point-in-time data; observation_times
    represent their availability times, not just measurement timestamps. Labels
    with availability >= cutoff are excluded. Caller establishes provenance and
    fixed sample spacing; this function never infers whether zeros were imputed.
    Optional quality statistics require an explicit original-observation mask.
    """
    x=np.asarray(observations, float); p=np.asarray(predictions, float); y=np.asarray(targets, float)
    if x.ndim != 2 or p.ndim != 3 or p.shape != y.shape or p.shape[1] != x.shape[1]:
        raise ValueError('expected observations [time,channel] and paired [origin,channel,lead]')
    ot=np.asarray(observation_times,dtype='datetime64[ns]'); it=np.asarray(issue_times,dtype='datetime64[ns]'); at=np.asarray(label_available_at,dtype='datetime64[ns]'); cut=np.datetime64(cutoff,'ns')
    if ot.shape != (len(x),) or it.shape != (len(p),) or at.shape != (len(p),) or np.isnat(cut) or np.isnat(ot).any() or np.isnat(it).any() or np.isnat(at).any(): raise ValueError('invalid timestamps')
    if (len(ot)>1 and np.any(np.diff(ot)<=np.timedelta64(0,'ns'))) or (len(it)>1 and np.any(np.diff(it)<=np.timedelta64(0,'ns'))) or np.any(at<it): raise ValueError('timestamps must be ordered and label availability must follow issue')
    if (config.include_missing_ratio or config.include_zero_ratio) and observation_mask is None: raise ValueError('quality features require original observation_mask')
    mask=np.isfinite(x) if observation_mask is None else np.asarray(observation_mask,bool) & np.isfinite(x)
    if mask.shape != x.shape: raise ValueError('observation_mask shape mismatch')
    tm=np.isfinite(y) if target_mask is None else np.asarray(target_mask,bool) & np.isfinite(y)
    if tm.shape != y.shape: raise ValueError('target_mask shape mismatch')
    oi=np.flatnonzero(ot<cut)[-(config.reference+config.recent):]; fi=np.flatnonzero((it<cut)&(at<cut))[-(config.reference+config.recent):]
    if len(oi)<config.reference+config.recent or len(fi)<config.reference+config.recent: raise ValueError('insufficient pre-cutoff observation or matured forecast windows')
    xx=np.where(mask[oi],x[oi],np.nan); pred=p[fi]; true=y[fi]; good=tm[fi]&np.isfinite(pred)
    features={k:[] for k in ('recent_level_shift','recent_scale_change','recent_trend_strength','period_strength','error_change_ratio','bias_shift')}
    ratios=[]
    for c in range(x.shape[1]):
        ref=xx[:config.reference,c]; rec=xx[config.reference:,c]; a=ref[np.isfinite(ref)]; b=rec[np.isfinite(rec)]
        level=scale=trend=period=np.nan
        if len(a)>=config.min_reference and len(b)>=config.min_recent:
            rs=float(np.std(a)); ss=float(np.std(b))
            if rs>config.min_scale:
                level=(float(np.mean(b))-float(np.mean(a)))/rs
                pos=np.flatnonzero(np.isfinite(rec)); trend=float(np.polyfit(pos,rec[pos],1)[0])*config.recent/rs
            if rs>config.min_scale and ss>config.min_scale: scale=float(np.log(ss/rs))
        if config.period is not None and len(xx)>=2*config.period:
            series=xx[:,c]; lag=config.period; ok=np.isfinite(series[:-lag])&np.isfinite(series[lag:])
            if ok.sum()>=max(config.min_reference,lag) and np.std(series[:-lag][ok])>config.min_scale and np.std(series[lag:][ok])>config.min_scale:
                period=float(np.corrcoef(series[:-lag][ok],series[lag:][ok])[0,1])
        features['recent_level_shift'].append(level); features['recent_scale_change'].append(scale); features['recent_trend_strength'].append(trend); features['period_strength'].append(period)
        # Equal weight per origin even if the valid lead count differs.
        residual=np.where(good[:,c,:], true[:,c,:]-pred[:,c,:], np.nan)
        counts=np.isfinite(residual).sum(axis=1)
        ae=np.divide(np.nansum(np.abs(residual),axis=1),counts,out=np.full(len(counts),np.nan),where=counts>0)
        bias=np.divide(np.nansum(residual,axis=1),counts,out=np.full(len(counts),np.nan),where=counts>0)
        ar=ae[:config.reference]; br=ae[config.reference:]; ab=bias[:config.reference]; bb=bias[config.reference:]
        ratio=shift=np.nan
        if np.isfinite(ar).sum()>=config.min_reference and np.isfinite(br).sum()>=config.min_recent:
            base=float(np.nanmean(ar));
            if base>config.min_scale:
                ratio=float(np.nanmean(br)/base); shift=float((np.nanmean(bb)-np.nanmean(ab))/base)
        features['error_change_ratio'].append(ratio);features['bias_shift'].append(shift);ratios.append(ratio)
    year_start = cut.astype('datetime64[Y]').astype('datetime64[ns]')
    next_year = (cut.astype('datetime64[Y]') + np.timedelta64(1, 'Y')).astype('datetime64[ns]')
    phase = float((cut - year_start) / (next_year - year_start))
    angle = 2 * np.pi * phase
    result={'schema_version':'openmle.event_statistics.v1','cutoff':str(cut)+'Z',
            'annual_position':{'sin':float(np.sin(angle)), 'cos':float(np.cos(angle))},
            'config':{'recent':config.recent,'reference':config.reference,'period':config.period,'min_recent':config.min_recent,'min_reference':config.min_reference,'min_scale':config.min_scale},
            'window':{'observations':len(oi),'matured_forecasts':len(fi),'channels':x.shape[1], 'observation_last_available_at':str(ot[oi[-1]])+'Z','label_last_available_at':str(at[fi].max())+'Z'},
            'features':{k:_summary(v) for k,v in features.items()}}
    if config.include_affected_fraction:
        r=np.asarray(ratios); valid=np.isfinite(r); result['features']['affected_channel_fraction']={'value':float(np.mean(r[valid]>=config.affected_error_ratio)) if valid.any() else None,'valid_channels':int(valid.sum()),'threshold':config.affected_error_ratio}
    if config.include_missing_ratio or config.include_zero_ratio:
        m=mask[oi]; data=x[oi]; quality={}
        if config.include_missing_ratio: quality['missing_ratio']=float(1-m.mean())
        if config.include_zero_ratio: quality['zero_ratio']=float(((data==0)&m).sum()/m.sum()) if m.any() else None
        result['quality']=quality
    return result
