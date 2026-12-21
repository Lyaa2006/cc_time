"""Causal original MLP threshold-persistence experiment, EIA h24 only."""
from __future__ import annotations
import argparse,json,time
from collections import deque
from pathlib import Path
import numpy as np
import torch
from .core import Config
from .runtime import OnlineTrigger
from .data import iter_cache
from .sparse_eia import test_records,START
from .eia_event_evaluation import summarize,mae_records,future_labels,evaluate

DAY=86400*10**9
QUANTILES=(80,85,90,95,97,99)


def replay():
    """Only prior, strictly completed feedback contributes to issue decisions."""
    torch.set_num_threads(2);model=OnlineTrigger(Config(seed=7,score_quantile=.99,score_history=100,calibration_mode='rescore'))
    pending=deque();history=deque(maxlen=35);rows=[];start=time.monotonic();last=None
    def issue(rec):
        nonlocal last
        now=rec.cutoff_ns
        if last is not None and now-last!=DAY:raise ValueError('expected uninterrupted daily grid')
        last=now
        while pending and pending[0][0]<now:
            available,eid,y=pending.popleft();p=model.pending[eid];m=np.isfinite(y)&np.isfinite(p['forecast']);n=m.sum(axis=0)
            err=np.where(m,np.abs(np.where(m,y,0)-np.where(m,p['forecast'],0)),0).sum(axis=0)
            mae=np.divide(err,n,out=np.full(n.shape,np.nan,dtype=float),where=n>0)
            model.observe(event_id=eid,target=y,available_at_ns=available,now_ns=now)
            history.append(mae)
        confirmed=None
        if len(history)==35:
            h=np.stack(history);good=np.isfinite(h).all(axis=0)
            if good.any():confirmed=float(np.mean(h[-7:,good].mean(axis=0)/(h[:28,good].mean(axis=0)+model.config.eps)))
        prior=np.asarray(model.scores,dtype=float).copy();eid=str(now)
        dec=model.issue(event_id=eid,version='chronos2_frozen',cutoff_ns=now,history_end_ns=rec.history_end_ns,
            history=rec.history,pre_adapt_forecast=rec.forecast,target_end_ns=rec.target_end_ns)
        flags={str(q):bool(dec['status']=='ready' and len(prior)>=model.config.min_score_history and dec['risk_score']>np.quantile(prior,q/100)) for q in QUANTILES}
        if flags['99'] != dec['trigger']:raise ValueError('q99 reconstruction mismatch')
        rows.append({'date':str(np.datetime64(now,'ns'))[:10], 'status':dec['status'],'risk':dec['risk_score'],
                     'threshold_q99':dec['threshold'],'revision':dec['model_revision'],'flags':flags,'confirmed_score':confirmed})
        pending.append((rec.target_end_ns,eid,rec.target))
    for i,rec in enumerate(iter_cache('eia930')):
        if rec.cutoff_ns>=START:break
        issue(rec)
        if (i+1)%500==0:print('historical',i+1,'seconds',round(time.monotonic()-start),flush=True)
    for i,rec in enumerate(test_records()):
        issue(rec)
        if (i+1)%100==0:print('test',i+1,'seconds',round(time.monotonic()-start),flush=True)
    return rows


def simulate(rows,q,hits,*,length=7,cooldown=28,limit=5):
    """Daily online gate. Cooldown starts at request, not publication."""
    if not 1<=hits<=length or q not in QUANTILES:raise ValueError('invalid rule')
    recent=deque(maxlen=length);previous=None;last_fire=None;counts={};out=[]
    for r in rows:
        day=np.datetime64(r['date'],'D')
        if previous is not None and day-previous!=np.timedelta64(1,'D'):recent.clear()
        previous=day
        recent.append(bool(r['flags'][str(q)]) if r['status']=='ready' else None)
        segment='pre' if r['date']<'2024-10-01' else 'validation' if r['date']<'2025-10-01' else 'test'
        valid=len(recent)==length and all(x is not None for x in recent)
        candidate=valid and sum(recent)>=hits
        budget_ok=segment=='pre' or counts.get(segment,0)<limit
        available=last_fire is None or day-last_fire>=np.timedelta64(cooldown,'D')
        fire=bool(candidate and budget_ok and available)
        if fire:last_fire=day;counts[segment]=counts.get(segment,0)+1
        out.append({'date':r['date'],'both_ready':valid,'confirmed_score':r['confirmed_score'],
                    'single_fire':fire,'confirmed_fire':False,'direct_fire':False,
                    'high_count':sum(x is True for x in recent),'candidate':bool(candidate),'status':r['status']})
    return out


def select_accumulated(results):
    """Select only when a cumulative rule actually hits a validation event."""
    def rank(item):
        name,res=item;v=res['validation'];delay=v['current_mean_delay_days']
        return (-v['current_events_hit'],len(v['requests']),delay if delay is not None else float('inf'),name)
    accumulated=[item for item in results.items() if item[1]['config']['window']==7]
    return min(accumulated,key=rank)[0] if any(item[1]['validation']['current_events_hit']>0 for item in accumulated) else None


def analyze(rows):
    dates,mae=mae_records('eia930');labels=future_labels(dates,mae)
    periods={'validation':('2024-10-01','2025-10-01'),'test':('2025-10-01','2026-09-01')}
    configs=([{'quantile':q,'hits':1,'window':1} for q in QUANTILES] +
             [{'quantile':q,'hits':h,'window':7} for q in QUANTILES for h in (2,3)])
    results={}
    for spec in configs:
        key=f"q{spec['quantile']}_k{spec['hits']}of{spec['window']}";rr=simulate(rows,spec['quantile'],spec['hits'],length=spec['window']);fires=[r['date'] for r in rr if r['single_fire']]
        unlimited=simulate(rows,spec['quantile'],spec['hits'],length=spec['window'],limit=999999)
        unlimited_fires=[r['date'] for r in unlimited if r['single_fire']]
        ungated=[{**r,'single_fire':r['candidate']} for r in rr]
        per={}
        for name,(start,end) in periods.items():
            confirmed=summarize(rr,start,end)
            unlimited_events=summarize(unlimited,start,end)
            candidate_events=summarize(ungated,start,end)
            future=evaluate(rr,labels,fires,start,end)
            matched=[];used=set()
            for event in confirmed['events']:
                lo=np.datetime64(event['start'],'D')-np.timedelta64(7,'D');hi=np.datetime64(event['end'],'D')
                hit=next((d for d in fires if d not in used and lo<=np.datetime64(d,'D')<=hi),None)
                if hit:used.add(hit)
                matched.append({'event_start':event['start'],'event_end':event['end'],'request':hit})
            per[name]={'current_events':len(confirmed['events']),'current_events_hit':confirmed['models']['single']['events_hit'],
                       'current_mean_delay_days':confirmed['models']['single']['mean_detection_delay_days'],
                       'current_events_matched_from_seven_days_before':sum(x['request'] is not None for x in matched),
                       'early_match_details':matched,
                       'candidate_events_hit_without_cooldown_or_budget':candidate_events['models']['single']['events_hit'],
                       'events_hit_with_cooldown_without_budget':unlimited_events['models']['single']['events_hit'],
                       'requests_with_cooldown_without_budget':unlimited_events['models']['single']['alarms'],
                       'future_with_cooldown_without_budget':evaluate(unlimited,labels,unlimited_fires,start,end),
                       'current_event_details':confirmed['events'], 'future':future,
                       'requests':[r['date'] for r in rr if start<=r['date']<end and r['single_fire']],
                       'candidate_days':sum(r['candidate'] for r in rr if start<=r['date']<end)}
        results[key]={'config':spec,**per}
    # Predeclared primary goal: current sustained events in historical validation,
    # with request budget already constrained to <=5. Ties: fewer alarms, lower
    # confirmation latency, then deterministic config order. This criterion is
    # exploratory because this data and prior outputs have already been examined.
    chosen=select_accumulated(results)
    return {'selection':'among accumulated rules only: validation current-event hits, then fewer requests, then lower delay; maximum five requests per validation/test, 28-day request cooldown',
       'selected':chosen,'selection_status':'selected by validation' if chosen else 'no accumulated rule hit a validation event; no rule selected',
       'budget':'five requests per segment; cooldown crosses boundary; pre-validation requests unlimited',
       'caution':'Exploratory previously inspected test; no search or version changes; only fixed frozen forecast. Test-period labels used solely post hoc, not for decisions.',
       'current_event_definition':'three consecutive decisions with known past 7/28 per-channel error ratio >=1.2, retrospective segment identification',
       'future_event_definition':'future 7-day pooled MAE >=1.2 times fixed predecision matured 28-day reference and at least 4 high days; retrospective only',
       'results':results}


def main():
    p=argparse.ArgumentParser();p.add_argument('--output-dir',type=Path,required=True);p.add_argument('--existing-rows',type=Path)
    args=p.parse_args();args.output_dir.mkdir(parents=True,exist_ok=False)
    rows=json.loads(args.existing_rows.read_text()) if args.existing_rows else replay()
    (args.output_dir/'rows.json').write_text(json.dumps(rows,indent=2,allow_nan=False)+'\n')
    report=analyze(rows);(args.output_dir/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print('selected',report['selected'])
    for name,v in report['results'].items():
        a,b=v['validation'],v['test'];print(name,'validation',len(a['requests']),a['current_events_hit'],'/',a['current_events'],'future',a['future']['events_hit'],'/',a['future']['events'], 'test',len(b['requests']),b['current_events_hit'],'/',b['current_events'],'future',b['future']['events_hit'],'/',b['future']['events'])
if __name__=='__main__':main()
