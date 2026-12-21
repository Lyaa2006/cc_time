"""Run every EIA template once on a chosen trigger request, recording each outcome."""
import argparse
import json
from pathlib import Path
import numpy as np
from .eia_fixed_ablation import load_inputs, SOURCE
from .template_agent_experience import AVAILABLE, METRIC, TemplateExperiment, causal_scales, deepseek, channel_reference
from .template_features import prepare_weather_groups, WEATHER_FIELD_UNITS, WEATHER_MODELS, validate_weather_fields
from . import evo_adapter
from .online_ledger import timestamp
from .template_events import prepare_event_groups, EVENT_FIELDS


def make_plan(prompt, validator, path):
    messages=[{'role':'user','content':json.dumps(prompt)}]
    failures=[]
    for _ in range(3):
        response=deepseek(messages); messages.append(response)
        try:
            text=response['content'].strip()
            if text.startswith('```'): text=text.split('\n',1)[1].rsplit('```',1)[0]
            plan=json.loads(text); validator(plan)
            path.write_text(json.dumps({'plan':plan,'prior_errors':failures},indent=2)+'\n')
            return plan
        except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
            failures.append(str(exc)); messages.append({'role':'user','content':'Invalid plan: '+str(exc)+'. Fix it using only the supplied channel IDs and supported fields; return the full corrected JSON.'})
    raise ValueError('plan failed validation after 3 attempts: '+str(failures[-1]))


def validate_weather_plan(plan, channel_ids):
    validate_weather_fields(plan['fields']); groups=plan['groups']; used=set()
    models=plan['models']
    if not isinstance(models,list) or not models or len(set(models))!=len(models) or any(m not in WEATHER_MODELS for m in models): raise ValueError('models must be distinct supported forecast models')
    if not isinstance(groups,list) or not groups: raise ValueError('groups must be a nonempty list')
    for g in groups:
        if not isinstance(g,dict) or set(g)!={'channels','latitude','longitude','location_description','mapping_basis'}: raise ValueError('each group must contain channels, latitude, longitude, location_description and mapping_basis')
        names=g['channels']
        if not isinstance(names,list) or not names or not all(isinstance(n,str) for n in names): raise ValueError('channels must be a nonempty list of strings')
        unknown=sorted(set(names)-set(channel_ids)); duplicates=sorted((set(names)&used) | {n for n in names if names.count(n)>1})
        if unknown or duplicates: raise ValueError(f'unknown channels {unknown}; duplicate channels {duplicates}; valid IDs {channel_ids}')
        used.update(names)
        if not -90<=float(g['latitude'])<=90 or not -180<=float(g['longitude'])<=180: raise ValueError('invalid coordinates')
        if not all(isinstance(g[k],str) and g[k].strip() for k in ('location_description','mapping_basis')): raise ValueError('location description and mapping basis required')


def prepare_weather_with_agent(prompt, ledger, indices, channel_ids, path):
    messages=[{'role':'user','content':json.dumps(prompt)}]; attempts=[]; best=None
    for _ in range(3):
        response=deepseek(messages);messages.append(response)
        try:
            text=response['content'].strip()
            if text.startswith('```'): text=text.split('\n',1)[1].rsplit('```',1)[0]
            plan=json.loads(text)
            if plan == {'action':'accept'} and best is not None:
                path.write_text(json.dumps({'attempts':attempts,'decision':'accepted_partial'},indent=2)+'\n')
                return best
            validate_weather_plan(plan,channel_ids)
            path.write_text(json.dumps({'attempts':attempts,'pending_plan':plan},indent=2)+'\n')
            prepared=prepare_weather_groups(ledger,indices,channel_ids,plan['groups'],fields=plan['fields'],models=plan['models'])
            attempts.append({'plan':plan,'status':'ready','coverage':prepared['audit']})
            best=(plan,prepared)
            if not prepared['audit'].get('unavailable_fields') and not prepared['audit'].get('unmapped_channels'):
                path.write_text(json.dumps({'attempts':attempts,'decision':'complete'},indent=2)+'\n')
                return best
            messages.append({'role':'user','content':'Weather preparation returned partial coverage: '+json.dumps({'fields':prepared['audit'].get('fields'), 'unavailable_fields':prepared['audit'].get('unavailable_fields'), 'unmapped_channels':prepared['audit'].get('unmapped_channels')})+'. Choose whether this is adequate. Return {"action":"accept"} or a complete revised plan with fields, models and groups.'})
        except Exception as exc:
            attempts.append({'error':str(exc)})
            messages.append({'role':'user','content':'Weather preparation failed: '+str(exc)+'. Choose supported fields, models, and region mappings; revise using this feedback and return full JSON. Do not invent coverage.'})
    path.write_text(json.dumps({'attempts':attempts},indent=2)+'\n')
    if best is not None: return best
    raise ValueError('weather preparation failed after 3 agent plans: '+attempts[-1]['error'])


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--event', required=True)
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--evidence-before')
    p.add_argument('--only-template', nargs='+', choices=AVAILABLE, help='Run only specified templates; suitable for filling failed attempts')
    p.add_argument('--skip-card', action='store_true', help='Write experimental results only; caller will merge and create the event card')
    args = p.parse_args()
    ledger, _, meta, _, _ = load_inputs()
    std, seasonal = causal_scales(np.datetime64(args.event, 'ns'))
    # Simulate publication at the next daily forecast origin; no actual model is published.
    publication = np.datetime64(args.event, 'ns') + np.timedelta64(1, 'D')
    exp = TemplateExperiment(ledger, publication, std, seasonal, days=28, evidence_before=args.evidence_before, channel_ids=meta['channel_ids'])
    out = args.output_dir.resolve(); out.mkdir(parents=True, exist_ok=False)
    evo_adapter.load_dotenv(SOURCE / '.env')
    report = {'event': args.event, 'simulated_publication': str(publication), 'publication_assumption': 'next daily origin; no actual publication or search latency measured', 'event_selection': 'precomputed q85 3-of-7 request; no Oracle labels used', 'history': 56, 'evaluation_days': 28, 'rolling_updates': 'strictly mature labels before each issue', 'results': {}, 'weather': {}}
    try:
        prompt = {'event_time':args.event,'channel_ids': exp.channel_ids, 'channel_reference':channel_reference(exp.channel_ids), 'available_weather_fields': WEATHER_FIELD_UNITS, 'available_models':WEATHER_MODELS, 'task': 'Choose weather variables and archived forecast model priority for this date and map channels to representative locations. Return JSON with fields, models and groups lists. Each group has channels, latitude, longitude, location_description, mapping_basis. Use reference metadata as evidence but note it is current reporting metadata, not a verified historical service-area map. Group geographically close authorities, omit channels when location is uncertain. Do not invent IDs; mark uncertainty.'}
        trigger_index = int(np.searchsorted(ledger.issue_times, timestamp(args.event)))
        if trigger_index >= len(ledger.issue_times) or ledger.issue_times[trigger_index] != timestamp(args.event):
            raise ValueError('trigger must match a forecast origin')
        ids = np.unique(np.concatenate([exp.indices, *exp.histories, [trigger_index]]))
        plan,exp.weather = prepare_weather_with_agent(prompt,ledger,ids,exp.channel_ids,out/'weather_plan.json'); groups = plan['groups']; fields = plan['fields']
        report['weather'] = exp.weather['audit']
        trigger_weather = exp.weather['values'][int(ledger.issue_times[trigger_index].astype('int64'))]
        report['weather_at_trigger'] = {
            'forecast_issue_time_utc': str(ledger.issue_times[trigger_index])+'Z',
            'features': report['weather']['fields'], 'unavailable_features': report['weather']['unavailable_fields'], 'forecast_horizon_hours': ledger.horizon,
            'availability': '48-hour lead and six-hour publication delay assumed; actual publication not independently verified',
            'groups': [{'location': group['location_description'], 'channel_count': len(group['channels']),
                        'forecast_summary': {
                            field: {'value':float(np.sum(trigger_weather[exp.channel_ids.index(group['channels'][0]), :, k])) if field in ('precipitation','rain','snowfall') else float(np.mean(trigger_weather[exp.channel_ids.index(group['channels'][0]), :, k])),
                                    'aggregation':'sum' if field in ('precipitation','rain','snowfall') else 'mean',
                                    'unit':WEATHER_FIELD_UNITS[field]}
                            for k,field in enumerate(report['weather']['fields'])}}
                       for group in report['weather']['groups']],
            'limitation': 'Agent-proposed representative locations are unverified and may poorly represent some channels.'}
    except Exception as exc:
        report['weather'] = {'error': str(exc)}
    try:
        prompt = {'channel_ids':exp.channel_ids, 'channel_reference':channel_reference(exp.channel_ids), 'available_event_fields':EVENT_FIELDS,
                  'task':'Select issue-time calendar event indicators and map channels to appropriate IANA timezone and jurisdiction groups. Return JSON with fields and groups. Each group requires channels, timezone, jurisdiction, mapping_basis. Use reference metadata as a clue, not verified historical local time: a reporting zone may differ from local civil time. Jurisdiction must be US for US federal holiday indicator. Map only defensible channels; unmapped channels stay unchanged. Mark uncertainty; do not invent external events.'}
        plan=make_plan(prompt,lambda p:prepare_event_groups(ledger,[],exp.channel_ids,p['groups'],fields=p['fields']),out/'event_plan.json')
        review={'task':'Review the proposed timezone and jurisdiction groups against the supplied reporting reference. Correct unsupported assignments where possible; omit uncertain channels. Reporting zones are clues, not necessarily local civil zones. Return the full corrected JSON with fields and groups.',
                'channel_reference':channel_reference(exp.channel_ids),'proposed_plan':plan}
        try:
            reviewed=make_plan(review,lambda p:prepare_event_groups(ledger,[],exp.channel_ids,p['groups'],fields=p['fields']),out/'event_plan_review.json')
            plan=reviewed
        except Exception as exc:
            raise ValueError('event plan review failed: '+str(exc)) from exc
        trigger_index=int(np.searchsorted(ledger.issue_times,timestamp(args.event)))
        if trigger_index>=len(ledger.issue_times) or ledger.issue_times[trigger_index]!=timestamp(args.event): raise ValueError('trigger must match a forecast origin')
        ids=np.unique(np.concatenate([exp.indices,*exp.histories,[trigger_index]]))
        exp.events=prepare_event_groups(ledger,ids,exp.channel_ids,plan['groups'],fields=plan['fields'])
        report['event_features']=exp.events['audit']
        trigger_events=exp.events['values'][int(ledger.issue_times[trigger_index].astype('int64'))]
        report['event_at_trigger']={'forecast_issue_time_utc':str(ledger.issue_times[trigger_index])+'Z',
            'feature':'known target-time local calendar indicators', 'fields':plan['fields'],
            'groups':[{'timezone':group['timezone'],'jurisdiction':group['jurisdiction'],'channels':group['channels'],
                       'active_fields':[field for k,field in enumerate(plan['fields']) if np.any(trigger_events[exp.channel_ids.index(group['channels'][0]),:,k]>0)]}
                      for group in plan['groups']],
            'limitation':'Channel timezone and jurisdiction are unverified agent-proposed mappings; federal observed holiday applies to federal employees.'}
    except Exception as exc:
        report['event_features']={'error':str(exc)}
    for name in (args.only_template or AVAILABLE):
        try:
            result = exp.run(name)
            report['results'][name] = result
            print(name, result['relative_improvement'], flush=True)
        except Exception as exc:
            report['results'][name] = {'error': str(exc)}
            print(name, 'ERROR', str(exc), flush=True)
        (out/'report.json').write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)+'\n')
    # The result attachment is separate from the retrieval-only card.
    try:
        if args.skip_card:
            report['retrieval_board'] = None
            (out/'report.json').write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)+'\n')
            print('output', out, flush=True)
            return
        from .template_experience_cards import write_event_card, summarize_context
        write_event_card(report, ledger, out/'retrieval_cards', out.name, report_path=out/'report.json',
                         summarizer=lambda r,c:summarize_context(r,c,chat=deepseek))
        report['retrieval_board'] = 'retrieval_cards/local_experience_board.jsonl'
    except Exception as exc:
        report['retrieval_board_error'] = str(exc)
    (out/'report.json').write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)+'\n')
    print('output', out, flush=True)

if __name__ == '__main__': main()
