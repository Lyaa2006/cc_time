"""One event-level Board card plus a separate, gated result attachment."""
from __future__ import annotations
import argparse
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
from statistic_tools import StatisticsConfig, diagnose
from .online_ledger import timestamp
from .eia_fixed_ablation import load_inputs
from search_improve.openworld_tta.global_experience_board import GlobalExperienceBoard

METRICS = ('test_nMAE_train_std', 'test_nMSE_train_std', 'test_mae_raw', 'test_mse_raw', 'test_MASE_daily_naive_train')
MIN_NMAE_IMPROVEMENT = 0.01
MAX_NMSE_WORSENING = 0.05


def summarize_context(report, retrieval, *, chat):
    """Summarize pre-cutoff calendar/weather facts only; never pass scores to the model."""
    cutoff = timestamp(report['event'])
    date = datetime.fromisoformat(str(cutoff)[:10])
    month = date.month
    season = 'winter' if month in (12, 1, 2) else 'spring' if month in (3, 4, 5) else 'summer' if month in (6, 7, 8) else 'autumn'
    calendar = {'date_utc':str(cutoff)[:10], 'weekday_utc':date.strftime('%A'), 'season':'Northern Hemisphere meteorological '+season}
    weather = report.get('weather_at_trigger')
    if weather:
        try:
            if timestamp(weather['forecast_issue_time_utc']) > cutoff: weather = None
        except (KeyError, TypeError, ValueError): weather = None
    attempted = 'event_residual' in report.get('results', {})
    event = report.get('event_at_trigger') if attempted else None
    if event:
        try:
            if timestamp(event['forecast_issue_time_utc']) > cutoff: event = None
        except (KeyError, TypeError, ValueError): event = None
    facts = {'calendar':calendar, 'weather':weather, 'event':event}
    prompt = {'facts':facts, 'instructions':[
        'Return JSON only with string fields calendar, weather, event, each at most 110 characters.',
        'Use only supplied facts. Do not infer holidays, weather severity, event impacts, causality, or model outcomes.',
        'Calendar weekday is UTC, not necessarily the local weekday. If weather is null, use an empty string.',
        'If event is null, use an empty string. Summarize only supplied known calendar indicators; do not invent external events.',
        'When weather is present, use a short qualitative description of supplied temperature, precipitation and wind, without numbers or location counts; do not infer climate anomalies.']}
    messages=[{'role':'user','content':json.dumps(prompt,ensure_ascii=False)}]
    for attempt in range(2):
        response=chat(messages,tools=None)
        try:
            text=response['content'].strip()
            if text.startswith('```'): text=text.split('\n',1)[1].rsplit('```',1)[0]
            result=json.loads(text)
            if not isinstance(result,dict) or any(not isinstance(result.get(k),str) or len(result[k])>110 for k in ('calendar','weather','event')): raise ValueError('invalid context summary')
            if weather is not None and not result['weather'].strip(): raise ValueError('weather summary is empty despite available forecast')
            if weather is not None and re.search(r'\d',result['weather']): raise ValueError('weather description must not contain model-generated numbers')
            break
        except (ValueError, TypeError, KeyError) as exc:
            if attempt == 1: raise ValueError('invalid context summary after retry: '+str(exc)) from exc
            messages.extend([response,{'role':'user','content':'Shorten each field to at most 110 characters; weather must contain no numbers. Return only valid JSON.'}])
    if weather is None: result['weather']=''
    else:
        result['weather']=(result['weather'].strip()+' Proxy locations and publication timing are unverified.').strip()
    if event is None: result['event']=''
    elif any(not str(g.get('channels','')) for g in event.get('groups',[])): raise ValueError('event snapshot has invalid groups')
    return {k:result[k] for k in ('calendar','weather','event')}, facts


def fallback_context(report, retrieval):
    cutoff=timestamp(report['event']); weather=report.get('weather_at_trigger'); event=report.get('event_at_trigger')
    def ready(item):
        try: return bool(item and timestamp(item['forecast_issue_time_utc']) <= cutoff)
        except (KeyError,TypeError,ValueError): return False
    w=''
    if ready(weather):
        w='Archived forecast available; proxy locations and publication timing unverified. Fields: '+', '.join(weather.get('features',[]))
    e=('Known calendar fields: '+', '.join(event.get('fields',[]))+'; channel timezone mappings are proxies.') if 'event_residual' in report.get('results',{}) and ready(event) else ''
    return {'calendar':retrieval['description']['calendar'], 'weather':w, 'event':e}


def event_context(ledger, event):
    """Daily mean of completed h24 target windows; no future labels enter."""
    cutoff = timestamp(event)
    ids = np.flatnonzero((ledger.issue_times < cutoff) & (ledger.label_available_at < cutoff))
    if len(ids) < 35: raise ValueError('at least 35 matured daily forecast origins required')
    ids = ids[-35:]
    if not np.all(np.diff(ledger.issue_times[ids]) == np.timedelta64(1, 'D')):
        raise ValueError('event statistics require 35 consecutive daily origins')
    y = np.asarray(ledger.targets[ids], float)
    valid = np.asarray(ledger.valid_mask[ids], bool) & np.isfinite(y)
    count = valid.sum(axis=2)
    daily = np.divide(np.where(valid, y, 0).sum(axis=2), count, out=np.full(count.shape, np.nan), where=count > 0)
    stats = diagnose(observations=daily, observation_times=ledger.label_available_at[ids],
        predictions=ledger.predictions[ids], targets=y, target_mask=valid,
        issue_times=ledger.issue_times[ids], label_available_at=ledger.label_available_at[ids],
        cutoff=cutoff, config=StatisticsConfig(period=7, include_affected_fraction=True))
    month = int(str(cutoff)[5:7]); season = ('winter' if month in (12,1,2) else 'spring' if month in (3,4,5) else 'summer' if month in (6,7,8) else 'autumn')
    return {'task': {'dataset':ledger.dataset_id, 'backbone':ledger.model_id, 'horizon_hours':ledger.horizon},
            'cutoff_time_utc':str(cutoff)+'Z', 'statistics':stats,
            'description':{'calendar':'UTC month %02d; Northern Hemisphere meteorological season: %s.' % (month, season),
                           'weather':'unknown', 'external_events':'unknown'},
            'observation_basis':'daily mean of matured h24 targets; valid leads only'}


def metric_changes(result):
    changes={}
    for name in METRICS:
        base=result.get('baseline',{}).get(name); adapted=result.get('adapted',{}).get(name)
        if not isinstance(base,(int,float)) or not isinstance(adapted,(int,float)) or not np.isfinite(base) or not np.isfinite(adapted):
            changes[name]=None
        elif base == 0:
            changes[name]=None
        else:
            changes[name]=(base-adapted)/abs(base)
    return changes


def template_label(name, result=None):
    """Describe the template and recorded configuration, without attributing effects."""
    from tta_template_tool import template_tool
    try:
        label = template_tool('describe', template=name)['description']
    except ValueError:
        label = 'Description unavailable for this template.'
    metadata = {'label': label}
    if not isinstance(result, dict):
        metadata['configuration_status'] = 'unavailable'
        return metadata
    provenance = result.get('feature_provenance') or {}
    config = {'options': dict(result.get('options') or {})}
    if isinstance(provenance.get('fields'), list):
        config['feature_fields'] = provenance['fields']
    elif isinstance(provenance.get('feature'), str):
        config['feature_description'] = provenance['feature']
    diagnostics = result.get('diagnostics') or []
    if isinstance(diagnostics, list) and diagnostics:
        for key in ('strength', 'history_windows'):
            values = [item.get(key) for item in diagnostics if isinstance(item, dict)]
            if values and all(v is not None and v == values[0] for v in values):
                config[key] = values[0]
    metadata['tested_configuration'] = config
    metadata['configuration_status'] = 'recorded'
    return metadata


def result_attachment(report):
    included=[]; failed=[]; excluded=[]
    for name, result in report['results'].items():
        if 'error' in result:
            failed.append({'template':name,'reason':str(result['error'])[:300]}); continue
        changes=metric_changes(result)
        nmae=changes['test_nMAE_train_std']; nmse=changes['test_nMSE_train_std']
        if nmae is None or nmse is None:
            failed.append({'template':name,'reason':'nMAE or nMSE relative change unavailable'}); continue
        if nmae < MIN_NMAE_IMPROVEMENT or nmse < -MAX_NMSE_WORSENING:
            excluded.append(name); continue
        parts=[]
        for metric, value in changes.items():
            if value is None:
                base=result.get('baseline',{}).get(metric); adapted=result.get('adapted',{}).get(metric)
                if isinstance(base,(int,float)) and isinstance(adapted,(int,float)) and np.isfinite(base) and np.isfinite(adapted):
                    parts.append(f'{metric}: {base:g} to {adapted:g} (relative change unavailable)')
                else: parts.append(f'{metric}: unavailable')
            elif value > 0: parts.append(f'{metric} decreased {value*100:.2f}%')
            elif value < 0: parts.append(f'{metric} increased {-value*100:.2f}%')
            else: parts.append(f'{metric} unchanged')
        entry={'template':name,'summary':'; '.join(parts)+'.', **template_label(name, result)}
        if name == 'weather_residual':
            provenance=result.get('feature_provenance') or report.get('weather') or {}
            groups=provenance.get('groups') or []
            sources=sorted({str(g['source']) for g in groups if g.get('source')})
            entry['weather_input']={
                'feature':provenance.get('feature','unknown'),
                'source':sources,
                'mapped_channels':len(provenance.get('mapped_channels',[])),
                'location_groups':len(groups),
                'limitation':'Representative locations are unverified; forecast publication timing is assumed. This describes template inputs, not weather conditions at the trigger.',
                'details':'See full experiment report for channel mappings, source URLs and availability assumptions.'}
            if report.get('weather_at_trigger'):
                entry['weather_at_trigger'] = report['weather_at_trigger']
        included.append(entry)
    return {'evaluation':{'origins':report['evaluation_days'], 'simulated_publication':report['simulated_publication'],
                'baseline':'frozen backbone forecast', 'interpretation':'lower is better for all metrics; rolling updates use only previously matured labels',
                'limitation':'single retrospective event, simulated publication; no independent validation'},
            'gate':{'minimum_nmae_relative_improvement':MIN_NMAE_IMPROVEMENT,
                    'maximum_nmse_relative_worsening':MAX_NMSE_WORSENING,
                    'missing_gate_metric':'not evaluated for gate',
                    'note':'Engineering thresholds, not statistical significance; complete results remain in experiment report.'},
            'templates':included,'not_included_count':len(excluded),'failed':failed}


def write_event_card(report, ledger, out, source_run_id, *, report_path=None, summarizer=None):
    # Compute evidence maturity from actual label availability, not a guessed date.
    publication=timestamp(report['simulated_publication']); i=int(np.searchsorted(ledger.issue_times,publication)); n=report['evaluation_days']
    if i+n>len(ledger.issue_times) or ledger.issue_times[i]!=publication: raise ValueError('evaluation origins unavailable')
    maturity=np.max(ledger.label_available_at[i:i+n]); cutoff=timestamp(report['event'])
    retrieval=event_context(ledger, cutoff); attachment=result_attachment(report)
    out.mkdir(parents=True, exist_ok=False)
    if summarizer is not None:
        try:
            description, facts = summarizer(report, retrieval)
            retrieval['description'] = description
            audit = {'input_facts':facts, 'description':description, 'status':'completed', 'caveat':'Model-generated; source facts and uncertainties retained for review.'}
        except Exception as exc:
            retrieval['description'] = fallback_context(report, retrieval)
            audit = {'status':'fallback', 'error':str(exc), 'description':retrieval['description']}
        (out/'context_summary_audit.json').write_text(json.dumps(audit,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
    (out/'statistics_detailed.json').write_text(json.dumps(retrieval['statistics'],indent=2,ensure_ascii=False,allow_nan=False)+'\n')
    for key, value in retrieval['statistics']['features'].items():
        if 'median' in value:
            retrieval['statistics']['features'][key] = {'median':value['median'], 'valid_channels':value['valid_channels']}
    if report_path is not None:
        attachment['full_report_ref'] = os.path.relpath(Path(report_path).resolve(), out.resolve())
    request={'task_id':f'{ledger.dataset_id}/{ledger.model_id}/h{ledger.horizon}',
             'event':{'event_id':str(report['event']), 'cutoff_clock':int(maturity.astype('int64'))+1}}
    # Only retrieval context is in card payload. Attachment path is envelope metadata,
    # outside the fields fed to the existing Kev and lexical selectors.
    card=GlobalExperienceBoard.make_card(request, {'retrieval_context':retrieval}, share_globally=False, source_run_id=source_run_id)
    attachment_name = 'linked_results_' + card['card_id'] + '.json'
    (out/attachment_name).write_text(json.dumps(attachment,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
    card.update(evidence_available_at_utc=str(maturity)+'Z',generated_at_utc=datetime.now(timezone.utc).isoformat(),
                historical_availability_is_simulated=True,evidence_protocol='trigger_request_all_templates_rolling_feedback',
                linked_results_ref=attachment_name)
    GlobalExperienceBoard(out/'local_experience_board.jsonl').append(card)
    return card


def load_linked_results(board_path, card):
    """Load the explicitly associated attachment after an event has been selected."""
    ref=card.get('linked_results_ref')
    if ref != 'linked_results_' + str(card.get('card_id', '')) + '.json':
        raise ValueError('card has no supported result attachment')
    board_dir = Path(board_path).parent
    attachment = json.loads((board_dir / ref).read_text())
    report = None
    report_ref = attachment.get('full_report_ref')
    if isinstance(report_ref, str):
        try:
            report = json.loads((board_dir / report_ref).read_text())
        except (OSError, ValueError):
            pass
    results = report.get('results', {}) if isinstance(report, dict) else {}
    for entry in attachment.get('templates', []):
        if isinstance(entry, dict) and entry.get('template'):
            # Preserve details already stored by newer cards when a report is absent.
            metadata = template_label(entry['template'], results.get(entry['template']))
            for key, value in metadata.items():
                if key not in entry:
                    entry[key] = value
    return attachment


def main():
    p=argparse.ArgumentParser(); p.add_argument('--report',type=Path,required=True); p.add_argument('--output-dir',type=Path,required=True)
    args=p.parse_args(); report=json.loads(args.report.read_text()); ledger,*_=load_inputs()
    from .template_agent_experience import deepseek
    from . import evo_adapter
    from .eia_fixed_ablation import SOURCE
    evo_adapter.load_dotenv(SOURCE/'.env')
    card=write_event_card(report,ledger,args.output_dir,args.report.parent.name,report_path=args.report,
                          summarizer=lambda r,c:summarize_context(r,c,chat=deepseek))
    print(json.dumps({'card_id':card['card_id'],'board':str(args.output_dir/'local_experience_board.jsonl'),'attachment':str(args.output_dir/card['linked_results_ref'])}))

if __name__=='__main__': main()
