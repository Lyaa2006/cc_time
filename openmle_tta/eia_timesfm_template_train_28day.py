"""Evaluate non-external current library templates on 29 EIA training triggers.

This is a deterministic task adapter, not a Claude-generated cold-start bundle.
Each trigger/configuration has independent cumulative state. Input caching and
historical baseline are from the existing EIA TimesFM train rollout.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
from types import SimpleNamespace
import numpy as np

from .cold_start_templates import _digest, _write
from .eia_fixed_ablation import PANEL, ROOT
from .online_ledger import ForecastLedger
from .rule_template_experience import SCHEMA
from .template_experience_cards import event_context
from .timersi_eia_timesfm25 import TimesFMGPUWorker
from .timersi_trigger_experience import PROFILE_VERSION, publish_template_report

CACHE = Path('/mnt/lyaa/time_series/outputs/eia930_load_chronos2_train_rollout_cache_v1/timesfm25/timesfm25.npz')
REQUESTS = ROOT/'outputs/fase_eia_timesfm25_fixed_q85_20261207/summary.json'
CHECKPOINT = Path('/mnt/lyaa/time_series/foundation_baselines/foundation_baselines/weights/timesfm-2.5')
TRAIN_END = np.datetime64('2025-10-01', 'ns')
TASK = {'dataset':'eia930', 'backbone':'timesfm25', 'horizon_hours':24}


def run(out, *, top_k=3, max_events=None):
    out = Path(out).resolve(); out.mkdir(parents=True, exist_ok=False)
    snapshot = out/'my_method_lib'
    shutil.copytree(ROOT/'my_method_lib', snapshot, ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    # Import the exact immutable snapshot whose hash appears in every report.
    import sys
    sys.path.insert(0, str(out))
    from my_method_lib.hyperparameters import FIT_HISTORY_DAYS
    from my_method_lib.pipeline import baseline, standardized, periodic_specialist, median_calibration, weekday_calibration, timersi_online_residual, channel_relationship
    from my_method_lib.feature_engineering.channel_relationships import residual_similarity_weights
    from timersi_u1.core import Forecast
    from timersi_u1.data import View
    digest = _digest(snapshot)
    with np.load(PANEL, allow_pickle=False) as z:
        times = z['times'].astype('datetime64[ns]'); causal = z['causal_inputs'].astype(np.float32)
        observed = z['observed_targets'].astype(np.float32); panel_meta = json.loads(str(z['metadata'].item()))
    with np.load(CACHE, allow_pickle=False) as z:
        origins = np.asarray(z['origins'], int); predictions = np.asarray(z['predictions'], np.float32)
        meta = json.loads(str(z['metadata'].item()))
    channels = panel_meta['channels']; issue = times[origins]
    if channels != meta['balancing_authorities'] or meta['context'] != 72 or meta['horizon'] != 24:
        raise ValueError('train cache does not match EIA task')
    if predictions.shape != (len(origins), len(channels), 24) or np.any(np.diff(issue) != np.timedelta64(1, 'D')):
        raise ValueError('train cache must contain continuous daily aligned forecasts')
    if np.any(np.diff(times) != np.timedelta64(1, 'h')):
        raise ValueError('panel must be contiguous hourly data')
    targets = np.stack([observed[i:i+24].T for i in origins]); available = issue + np.timedelta64(24, 'h')
    ledger = ForecastLedger(predictions, targets, issue, available, dataset_id='eia930', model_id='timesfm25',
                            layout_id='eia930-train-h24', frequency_seconds=3600, protocol='eia930-train')
    triggers = json.loads(REQUESTS.read_text())['historical_requests']
    if len(triggers) != 29 or len(set(triggers)) != 29: raise ValueError('expected 29 unique train triggers')
    if max_events is not None:
        if max_events < 1: raise ValueError('max_events must be positive')
        triggers = triggers[:max_events]
    config = {'task':TASK, 'triggers':triggers, 'days':28, 'fit_history_days':list(FIT_HISTORY_DAYS),
              'period_hours':[12,24], 'blocked_period_hours':[168], 'library_sha256':digest,
              'evaluation':'first 28 daily origins after trigger, nMAE normalized by per-channel pre-trigger train std',
              'scope':'train-only retrospective, fresh cumulative state per event and configuration',
              'adaptation':'deterministic EIA task adapter; not a Claude-generated bundle',
              'baseline':'saved GPU TimesFM train point cache; standardized template reruns frozen backbone on GPU',
              'excluded_external':['weather_calibration','event_calibration','geographic_calibration'],
              'channel_relationship':'fixed initial graph from strictly mature baseline residual correlations, 3 neighbors, no external geography',
              'causal_rule':'historical label availability strictly before issue; actual 28-day evidence before train end',
              'training_end_exclusive':str(TRAIN_END)+'Z', 'no_external_context':True,
              'limitation':'single selected training episodes can overlap; hyperparameters selected on same 28-day evaluation'}
    _write(out/'config.json', config)
    std_cache = {}; worker = TimesFMGPUWorker(CHECKPOINT)
    board = out/'experience_board.jsonl'; reports=[]
    try:
      for event_number, trigger_str in enumerate(triggers, 1):
        trigger = np.datetime64(trigger_str, 'ns')
        idx = np.searchsorted(issue, trigger + np.arange(1,29).astype('timedelta64[D]'))
        expected = trigger + np.arange(1,29).astype('timedelta64[D]')
        if np.any(idx >= len(issue)) or not np.array_equal(issue[idx], expected): raise ValueError('missing future train origins')
        if np.max(available[idx]) >= TRAIN_END: raise ValueError('28-day outcomes cross training boundary')
        trigger_pos = int(np.searchsorted(times, trigger)); std = np.maximum(causal[:trigger_pos].astype(float).std(axis=0), 1e-6)
        raw = predictions[idx].astype(float); truth = targets[idx].astype(float); mask = np.isfinite(truth)
        if not mask.any() or not np.isfinite(raw).all(): raise ValueError('missing baseline/targets')
        raw_score = float(np.abs((raw-truth)/std[None,:,None])[mask].mean())
        if raw_score <= 0: raise ValueError('zero baseline score')
        cohort = hashlib.sha256((str(trigger)+'|eia-timesfm-train-28d').encode()).hexdigest()
        evaluation = {'cohort_id':cohort, 'start_utc':str(expected[0])+'Z', 'last_origin_utc':str(expected[-1])+'Z',
                      'end_exclusive_utc':str(expected[-1]+np.timedelta64(1,'D'))+'Z',
                      'evidence_available_at_utc':str(np.max(available[idx]))+'Z', 'origin_count':28,
                      'metric':'nMAE', 'direction':'minimize', 'baseline_score':raw_score}
        variants = [('baseline',{}), ('standardized',{})] + [('periodic_specialist',{'period_hours':p}) for p in (12,24)]
        variants += [(name,{'initial_fit_history_days':days}) for name in
                     ('median_calibration','weekday_calibration','timersi_online_residual','channel_relationship') for days in FIT_HISTORY_DAYS]
        states = {i:None for i in range(len(variants))}; outputs = [[] for _ in variants]
        failure = {}; initial_count = {}; graphs = {}; last_visible = None
        for day_number, ledger_index in enumerate(idx):
            now=issue[ledger_index]; panel_index=origins[ledger_index]; x=causal[panel_index-72:panel_index].astype(float)
            if x.shape != (72,len(channels)) or not np.isfinite(x).all(): raise ValueError('invalid 72-hour context')
            eligible = np.flatnonzero((issue < now) & (available < now))
            # On initialization provide up to 365 days; subsequently only newly matured records.
            if last_visible is None:
                feed = eligible[issue[eligible] >= now-np.timedelta64(365,'D')]
            else:
                feed = eligible[(available[eligible] >= last_visible)]
            last_visible = now
            h = {'base':predictions[feed].astype(float), 'target':targets[feed].astype(float),
                 'issue_times':issue[feed], 'label_available_at':available[feed], 'current_issue_time':now}
            base=raw[day_number][None,:,:]
            class CachedNative:
                def native(self, view):
                    p=base[0,:,:,None]; return Forecast(p,np.repeat(p[...,None],9,axis=-1)).validate()
            view=View([{'id':name,'y':x[:,k][None,:], 'timestamps':times[panel_index-72:panel_index+24],
                        'known':{},'past':{},'known_raw':{},'past_raw':{},'static':{}}
                       for k,name in enumerate(channels)],24,24,['target'],'h')
            memory=[{'source':'raw','starts':[str(issue[k])], 'ids':channels, 'targets':['target'],
                     'point':predictions[k,:,:,None].astype(float), 'truth':targets[k,:,:,None].astype(float)} for k in feed]
            for v,(name,params) in enumerate(variants):
                if v in failure: continue
                try:
                    if name=='baseline': result=baseline.pipeline(x,h,base,None)
                    elif name=='periodic_specialist': result=periodic_specialist.pipeline(x,h,base,None,period_hours=params['period_hours'],frequency_seconds=3600)
                    elif name=='standardized':
                        key=str(now)
                        if key not in std_cache:
                            from my_method_lib.preprocessing.transforms import standardize
                            normalized,_=standardize(x); point,_=worker.forecast(normalized.T)
                            std_cache[key]=point[None,:,:]
                        result=standardized.pipeline(x,h,base,lambda transformed:std_cache[key])
                    elif name=='timersi_online_residual':
                        result,states[v]=timersi_online_residual.predict_online(view,CachedNative(),memory,states[v],**params)
                        result=result.point[:,:,0][None,:,:]
                    elif name=='channel_relationship':
                        if v not in graphs:
                            selected = issue[feed] >= now - np.timedelta64(params['initial_fit_history_days'], 'D')
                            graphs[v] = residual_similarity_weights(h['base'][selected], h['target'][selected])
                        graph_history = dict(h, channel_relationship={'weights':graphs[v]})
                        result,states[v]=channel_relationship.pipeline_online(x,graph_history,base,None,states[v],**params)
                    else:
                        module=median_calibration if name=='median_calibration' else weekday_calibration
                        result,states[v]=module.pipeline_online(x,h,base,None,states[v],**params)
                    result=np.asarray(result,float)
                    if result.shape != base.shape or not np.isfinite(result).all(): raise ValueError('invalid forecast')
                    outputs[v].append(result[0])
                    if day_number == 0 and 'initial_fit_history_days' in params:
                        initial_count[v]=int(np.sum(issue[feed] >= now-np.timedelta64(params['initial_fit_history_days'],'D')))
                except Exception as exc:
                    failure[v]=f'{type(exc).__name__}: {exc}'
        folder=out/'events'/trigger_str;folder.mkdir(parents=True)
        (folder/'predictions').mkdir()
        np.savez_compressed(folder/'scoring_data.npz', issue_times=expected, baseline=raw, targets=truth,
                            train_std=std, label_available_at=available[idx])
        candidates=[]
        for v,(name,params) in enumerate(variants):
            row={'template':name,'parameters':params,'cohort_id':cohort}
            if v in failure: row.update(status='failed', reason=failure[v])
            elif len(outputs[v]) != 28: row.update(status='failed',reason='incomplete 28-day predictions')
            else:
                pred=np.stack(outputs[v]);score=float(np.abs((pred-truth)/std[None,:,None])[mask].mean())
                variant_id=hashlib.sha256((name+'\0'+json.dumps(params,sort_keys=True)).encode()).hexdigest()[:16]
                np.savez_compressed(folder/'predictions'/(variant_id+'.npz'),prediction=pred)
                row.update(status='complete',score=score,scored_points=int(mask.sum()),variant_id=variant_id)
                if v in initial_count: row['initial_available_origins']=initial_count[v]
            candidates.append(row)
        candidates += [{'template':'periodic_specialist','parameters':{'period_hours':168},'status':'blocked','reason':'72-hour context has fewer than two cycles'}]
        report={'schema_version':SCHEMA,'library_sha256':digest,'task':TASK,'evaluation':evaluation,'candidates':candidates,
                'provenance':{'trigger':str(trigger)+'Z','limitations':config['limitation'],
                              'adapter':config['adaptation'],'baseline':config['baseline']}}
        _write(folder/'report.json',report)
        query=event_context(ledger,trigger);query.update(profile_version=PROFILE_VERSION,
              description={'event':'External conditions were not used; the available context is historical load statistics.'},
              profile_source='no_external_data')
        _write(folder/'query_context.json',query)
        card, added=publish_template_report(board_path=board,query_path=folder/'query_context.json',
                 report_path=folder/'report.json',source_run_id='timesfm-train-'+trigger_str,library_root=snapshot,top_k=top_k)
        reports.append({'trigger':trigger_str,'card_id':card['card_id'],'added':added,
                        'successful':sum(c['status']=='complete' for c in candidates),'failed':len(failure)})
        _write(out/'progress.json',{'events_complete':len(reports),'events_total':len(triggers),'last':reports[-1]})
        print(json.dumps(reports[-1]),flush=True)
    finally:
        worker.close()
    if _digest(snapshot)!=digest: raise ValueError('template snapshot changed during evaluation')
    _write(out/'finished.json',{'status':'complete','events':reports,'event_count':len(reports),'board':str(board)})


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--top-k',type=int,default=3);p.add_argument('--max-events',type=int,help='Limit events for an explicitly separate smoke run')
    a=p.parse_args();run(a.output_dir,top_k=a.top_k,max_events=a.max_events)


if __name__=='__main__': main()
