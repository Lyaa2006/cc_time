"""Post-hoc EIA event diagnostics for the retained accumulation ablation."""
from __future__ import annotations
import numpy as np
from .data import iter_cache
from .sparse_eia import test_records


def summarize(rows,start,end,*,threshold=1.2,minimum=3):
    """Describe known-at-decision 7/28 ratio episodes; no policy inputs created."""
    selected=[r for r in rows if start<=r['date']<end and r['both_ready']]
    mask=[r['confirmed_score'] is not None and r['confirmed_score']>=threshold for r in selected]
    events=[];i=0
    while i<len(selected):
        if not mask[i]:i+=1;continue
        j=i+1
        while j<len(selected) and mask[j] and np.datetime64(selected[j]['date'])-np.datetime64(selected[j-1]['date'])==np.timedelta64(1,'D'):j+=1
        if j-i>=minimum:events.append((i,j))
        i=j
    details=[]
    for lo,hi in events:
        matched=[k for k in range(lo,hi) if selected[k]['single_fire']]
        details.append({'start':selected[lo]['date'],'end':selected[hi-1]['date'],'days':hi-lo,
            'avg_ratio':float(np.mean([r['confirmed_score'] for r in selected[lo:hi]])),
            'single_first':selected[matched[0]]['date'] if matched else None,
            'single_delay_days':matched[0]-lo if matched else None})
    hits=[d for d in details if d['single_first']]
    return {'events':details,'models':{'single':{'alarms':sum(r['single_fire'] for r in selected),
        'events_hit':len(hits),'event_count':len(details),
        'mean_detection_delay_days':float(np.mean([d['single_delay_days'] for d in hits])) if hits else None}}}


def mae_records(dataset):
    if dataset!='eia930':raise ValueError('this retained audit is EIA h24 only')
    dates=[];maelist=[]
    for source in (iter_cache('eia930'),test_records()):
        for rec in source:
            mask=np.isfinite(rec.forecast)&np.isfinite(rec.target)
            if not mask.any():continue
            dates.append(str(np.datetime64(rec.cutoff_ns,'ns'))[:10])
            maelist.append(float(np.abs(rec.forecast[mask].astype(float)-rec.target[mask].astype(float)).mean()))
    return np.asarray(dates),np.asarray(maelist)


def future_labels(dates,mae):
    """Retrospective evaluation only; no returned value is used for issue."""
    labels={}
    for i in range(29,len(dates)-6):
        d=np.datetime64(dates[i],'D')
        if not all(np.datetime64(dates[j],'D')==d+np.timedelta64(j-i,'D') for j in range(i-29,i+7)):continue
        ref=mae[i-29:i-1].mean()
        if ref<=1e-6 or not np.isfinite(ref):continue
        values=mae[i:i+7]/ref
        labels[dates[i]]={'positive':bool(values.mean()>=1.2 and (values>=1.2).sum()>=4),
                          'future7_ratio':float(values.mean()),'past28_mae':float(ref)}
    return labels


def evaluate(rows,labels,fire_dates,start,end):
    usable=[r['date'] for r in rows if start<=r['date']<end and r['both_ready'] and r['date'] in labels
            and np.datetime64(r['date'],'D')+np.timedelta64(7,'D')<=np.datetime64(end,'D')]
    positive=[d for d in usable if labels[d]['positive']];events=[]
    for d in positive:
        dt=np.datetime64(d,'D')
        if events and dt<=np.datetime64(events[-1][-1],'D')+np.timedelta64(7,'D'):events[-1].append(d)
        else:events.append([d])
    usable_set=set(usable);dates=[d for d in fire_dates if start<=d<end and d in labels and d in usable_set]
    used=set();detail=[]
    for group in events:
        lo=np.datetime64(group[0],'D')-np.timedelta64(7,'D');hi=np.datetime64(group[-1],'D')
        hit=next((d for d in dates if d not in used and lo<=np.datetime64(d,'D')<=hi),None)
        if hit:used.add(hit)
        detail.append({'positive_window_start':group[0],'positive_window_end':group[-1],'first_matched_alarm':hit})
    return {'usable_days':len(usable),'positive_days':len(positive),'events':len(events),'alarms':len(dates),
            'events_hit':sum(x['first_matched_alarm'] is not None for x in detail),
            'alarm_future_positive':sum(labels[d]['positive'] for d in dates),
            'mean_future7_ratio':float(np.mean([labels[d]['future7_ratio'] for d in dates])) if dates else None,
            'details':detail}
