"""DeepSeek tool-calling retrospective EIA h24 template experience run.

One event per invocation. Model calls are opt-in; tool execution is constrained to
registered templates and never executes model-generated Python.
"""
from __future__ import annotations
import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import Request, urlopen
from urllib.error import HTTPError, URLError
import numpy as np

from .eia_fixed_ablation import load_inputs, PANEL, SOURCE
from .evaluate_eia_original import original_metrics
from .online_ledger import timestamp
from . import evo_adapter
from .template_features import enrich, prepare_weather_groups, WEATHER_FIELD_UNITS, WEATHER_MODELS
from .template_events import prepare_event_groups, EVENT_FIELDS
from tta_template_tool import template_tool

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'search_improve'))
from openworld_tta.global_experience_board import GlobalExperienceBoard

AVAILABLE = ('robust_residual', 'affine_residual', 'periodic_residual',
             'spectral_residual', 'lowrank_residual', 'state_analogue', 'neighbor_residual',
             'event_residual', 'conditional_ridge', 'nonlinear_residual', 'weather_residual')
METRIC = 'test_nMAE_train_std'


def channel_reference(channel_ids):
    data=json.loads((ROOT/'openmle_tta/resources/eia930_reporting_metadata.json').read_text())
    lookup={r['code']:r for r in data['records']}
    return {'source':data['source'], 'retrieved_at':data['retrieved_at'], 'limitation':data['limitation'],
            'channels':[lookup.get(name,{'code':name,'status':'not found'}) for name in channel_ids]}


def causal_scales(cutoff):
    """Freeze evaluator scales using only panel inputs preceding the event."""
    with np.load(PANEL, allow_pickle=False) as z:
        times = np.asarray(z['times'], dtype='datetime64[ns]')
        end = int(np.searchsorted(times, cutoff))
        x = np.asarray(z['causal_inputs'][:end], dtype=np.float64)
    if len(x) < 25 or not np.isfinite(x).all():
        raise ValueError('insufficient finite pre-event observations for metric scales')
    return np.maximum(x.std(axis=0), 1e-6), np.maximum(np.abs(x[24:] - x[:-24]).mean(axis=0), 1e-6)


class TemplateExperiment:
    def __init__(self, ledger, cutoff, std, seasonal, *, days=7, history=56, evidence_before=None, channel_ids=None):
        self.ledger, self.cutoff = ledger, timestamp(cutoff)
        self.std, self.seasonal = std, seasonal
        if days < 1 or history < 3 or ledger.predictions.ndim != 3:
            raise ValueError('need positive days, at least 3 history windows, and [origin,channel,lead] arrays')
        i = int(np.searchsorted(ledger.issue_times, self.cutoff))
        if i >= len(ledger.issue_times) or ledger.issue_times[i] != self.cutoff:
            raise ValueError('event must match a forecast issue time exactly')
        self.indices = np.arange(i, i + days)
        if self.indices[-1] >= len(ledger.issue_times):
            raise ValueError('insufficient post-event forecast origins')
        expected = self.cutoff + np.arange(days) * np.timedelta64(1, 'D')
        if not np.array_equal(ledger.issue_times[self.indices], expected):
            raise ValueError('evaluation requires consecutive daily origins')
        self.history = history
        self.channel_ids = list(channel_ids) if channel_ids is not None else [str(i) for i in range(ledger.predictions.shape[1])]
        if len(self.channel_ids) != ledger.predictions.shape[1] or len(set(self.channel_ids)) != len(self.channel_ids):
            raise ValueError('channel_ids must uniquely identify all channels')
        self.weather = None
        self.events = None
        self.histories = []
        for j in self.indices:
            # Explicit strict-before even if an older ledger used <=.
            ids = np.flatnonzero((ledger.issue_times < ledger.issue_times[j]) &
                                 (ledger.label_available_at < ledger.issue_times[j]))[-history:]
            if len(ids) != history:
                raise ValueError('insufficient strictly matured history')
            self.histories.append(ids)
        self.maturity = np.max(ledger.label_available_at[self.indices])
        if evidence_before is not None and self.maturity >= timestamp(evidence_before):
            raise ValueError('evaluation evidence does not mature strictly before boundary')
        self.baseline = self.score(ledger.predictions[self.indices])
        self.runs = []

    def score(self, predictions):
        l = self.ledger
        return original_metrics(predictions, l.targets[self.indices], l.valid_mask[self.indices], self.std, self.seasonal)

    def run(self, template, options=None):
        if template not in AVAILABLE:
            raise ValueError('template unavailable: EIA adapter lacks its required verified inputs')
        if options is None:
            options = {}
        if not isinstance(options, dict):
            raise ValueError('options must be an object')
        # Bound cost and prevent an agent from requesting a larger history than supplied.
        if 'window' in options and (not isinstance(options['window'], int) or not 1 <= options['window'] <= self.history):
            raise ValueError('window must be an integer within supplied history')
        options = {'window': self.history, **options}
        predictions, diagnostics, provenance = [], [], None
        l = self.ledger
        started = time.monotonic()
        for j, ids in zip(self.indices, self.histories):
            issue = l.issue_times[j]
            targets = np.where(l.valid_mask[ids], l.targets[ids], np.nan)
            data = {'past_predictions': l.predictions[ids], 'past_targets': targets,
                    'current_forecast': l.predictions[j], 'history_available_at': l.label_available_at[ids], 'issued_at': issue}
            if template == 'periodic_residual':
                # UTC issue weekday, explicitly not a local-channel calendar.
                data.update(past_phases=l.issue_times[ids].astype('datetime64[D]').astype(int) % 7,
                            current_phase=int(issue.astype('datetime64[D]').astype(int) % 7))
            provenance = enrich(data, l, ids, j, template, self.weather, self.events)
            result = template_tool('run', template=template, data=data, options=options)
            predictions.append(result['prediction'])
            diagnostics.append(result['diagnostics'])
        scores = self.score(np.stack(predictions))
        result = {'template': template, 'options': options, 'baseline': self.baseline, 'adapted': scores,
                  'improved': scores[METRIC] < self.baseline[METRIC],
                  'relative_improvement': (self.baseline[METRIC] - scores[METRIC]) / self.baseline[METRIC] if self.baseline[METRIC] else 0.,
                  'feature_provenance': provenance,
                  'elapsed_seconds': time.monotonic() - started,
                  'diagnostics': json.loads(json.dumps(diagnostics, default=lambda x: x.tolist() if isinstance(x, np.ndarray) else x.item() if isinstance(x, np.generic) else str(x)))}
        self.runs.append(result)
        return result


def catalog():
    items = template_tool('list_all')['templates']
    return [{'name': x['name'], 'category': x['category'], 'description': x['description'],
             'required_inputs': x['required_inputs'], 'options': x['options'],
             'available': x['name'] in AVAILABLE,
             'feature_note': ('requires prepare_weather first; map channel groups to locations' if x['name'] == 'weather_residual' else 'requires prepare_events first; select calendar features and map timezones' if x['name'] == 'event_residual' else 'built-in issue-time features') } for x in items]


def deepseek(messages, *, tools=None):
    key = os.environ.get('DEEPSEEK_API_KEY', '').strip()
    if not key:
        raise RuntimeError('DEEPSEEK_API_KEY is required')
    base = os.environ.get('DEEPSEEK_BASE_URL', 'https://api.deepseek.com/v1').rstrip('/')
    # The explicitly configured provider can expose an OpenAI-compatible endpoint.
    from urllib.parse import urlsplit
    parsed = urlsplit(base)
    if parsed.scheme not in ('http', 'https') or not parsed.hostname:
        raise ValueError('DEEPSEEK_BASE_URL must be an HTTP(S) endpoint')
    url = base if base.endswith('/chat/completions') else base + '/chat/completions'
    body = {'model': os.environ.get('DEEPSEEK_MODEL', 'deepseek-chat'), 'temperature': 0, 'messages': messages}
    if tools:
        body.update(tools=tools, tool_choice='auto')
    req = Request(url, data=json.dumps(body, ensure_ascii=False).encode(),
                  headers={'Authorization': 'Bearer ' + key, 'Content-Type': 'application/json'})
    for attempt in range(3):
        try:
            with urlopen(req, timeout=120) as response:
                return json.loads(response.read())['choices'][0]['message']
        except HTTPError as exc:
            if exc.code not in (408, 429, 500, 502, 503, 504) or attempt == 2: raise
        except (URLError, TimeoutError, ConnectionError):
            if attempt == 2: raise
        time.sleep(2 ** attempt)
    raise RuntimeError('unreachable')


TOOLS = [{'type': 'function', 'function': {'name': 'run_template',
    'description': 'Execute a registered template on the EIA event; return actual 7-day paired metrics.',
    'parameters': {'type': 'object', 'properties': {'template': {'type': 'string'},
        'options': {'type': 'object', 'description': 'Template options; use defaults unless necessary.'}},
        'required': ['template']}}},
    {'type': 'function', 'function': {'name': 'prepare_weather',
     'description': 'Select relevant weather variables and fetch available archived forecasts for named channel groups. Unmapped channels stay uncorrected. Mapping claims are unverified. Each variable incurs a request per group. Call before weather_residual.',
     'parameters': {'type': 'object', 'properties': {'models': {'type':'array','items':{'type':'string','enum':list(WEATHER_MODELS)},'minItems':1,'uniqueItems':True}, 'fields': {'type':'array', 'items':{'type':'string', 'enum':list(WEATHER_FIELD_UNITS)}, 'minItems':1, 'uniqueItems':True}, 'groups': {'type':'array', 'items': {'type':'object',
        'properties': {'channels': {'type':'array', 'items':{'type':'string'}}, 'latitude':{'type':'number'}, 'longitude':{'type':'number'},
        'location_description':{'type':'string'}, 'mapping_basis':{'type':'string','description':'Basis or uncertainty for channel-location assignment; cite source URL if known.'}},
        'required':['channels','latitude','longitude','location_description','mapping_basis']}}}, 'required':['groups','fields','models']}}},
    {'type':'function','function':{'name':'prepare_events',
     'description':'Prepare selected known local calendar event indicators for named channels. Channel timezone and jurisdiction mappings are unverified agent proposals; unmapped channels remain unchanged. No real-world external events are inferred.',
     'parameters':{'type':'object','properties':{'fields':{'type':'array','items':{'type':'string','enum':list(EVENT_FIELDS)},'minItems':1,'uniqueItems':True},
       'groups':{'type':'array','items':{'type':'object','properties':{'channels':{'type':'array','items':{'type':'string'}},'timezone':{'type':'string'},'jurisdiction':{'type':'string'},'mapping_basis':{'type':'string'}},'required':['channels','timezone','jurisdiction','mapping_basis']}}},'required':['fields','groups']}}}]


def run_agent(experiment, *, max_calls=1, chat=deepseek, preferred_template=None):
    if not 1 <= max_calls <= 10:
        raise ValueError('max_calls must be between 1 and 10')
    context = {'dataset': 'eia930', 'event_time_utc': str(experiment.cutoff),
               'history_origins': experiment.history, 'evaluation_origins': len(experiment.indices),
               'metric': METRIC, 'metric_direction': 'minimize', 'catalog': catalog(),
               'channel_ids': experiment.channel_ids,
               'channel_reference':channel_reference(experiment.channel_ids),
               'availability': 'For weather_residual first call prepare_weather. For event_residual first call prepare_events with supported calendar fields and named timezone groups. Mappings are unverified; unmapped channels stay unchanged. Other features are issue-time calendar, base forecast states and forecast-correlation graph. Periodic phase is UTC issue weekday.',
               'event_feature_catalog':EVENT_FIELDS,
               'weather_model_catalog':WEATHER_MODELS,
               'preferred_template': preferred_template,
               'warning': 'Evaluation feedback is retrospective; use defaults, avoid tuning. Select at least one available template. If preferred_template is provided, try it if inputs can be prepared. For weather, start with one channel from channel_ids and a reasonable representative location; do not invent channel IDs.'}
    messages = [{'role': 'system', 'content': 'You are an EIA template adaptation agent. Call run_template to execute a suitable template. Never invent results.'},
                {'role': 'user', 'content': json.dumps(context, ensure_ascii=False)}]
    transcript = []
    calls = 0
    weather_calls = 0
    event_calls = 0
    # Count errors too, and cap round trips even when the model does not call a tool.
    for _ in range(max_calls + 6):
        response = chat(messages, tools=TOOLS)
        messages.append(response)
        invocations = response.get('tool_calls') or []
        if not invocations:
            break
        for call in invocations:
            try:
                name = call.get('function', {}).get('name')
                args = json.loads(call['function']['arguments'])
                if not isinstance(args, dict): raise ValueError('invalid arguments')
                if name == 'run_template':
                    calls += 1
                    if calls > max_calls: raise ValueError('template execution budget exhausted')
                    if set(args) - {'template', 'options'}: raise ValueError('invalid arguments')
                    result = experiment.run(args['template'], args.get('options'))
                elif name == 'prepare_weather':
                    weather_calls += 1
                    if weather_calls > 3: raise ValueError('weather preparation budget exhausted')
                    if set(args) != {'groups', 'fields', 'models'}: raise ValueError('invalid arguments: fields, models and groups required')
                    indices = np.unique(np.concatenate([experiment.indices, *experiment.histories]))
                    experiment.weather = prepare_weather_groups(experiment.ledger, indices, experiment.channel_ids, args['groups'], fields=args['fields'], models=args['models'])
                    result = {'status':'ready', 'provenance':experiment.weather['audit'], 'issue_count':len(indices)}
                elif name == 'prepare_events':
                    event_calls += 1
                    if event_calls > 3: raise ValueError('event preparation budget exhausted')
                    if set(args) != {'groups', 'fields'}: raise ValueError('invalid arguments: fields and groups required')
                    indices = np.unique(np.concatenate([experiment.indices, *experiment.histories]))
                    experiment.events = prepare_event_groups(experiment.ledger, indices, experiment.channel_ids, args['groups'], fields=args['fields'])
                    result = {'status':'ready', 'provenance':experiment.events['audit'], 'issue_count':len(indices)}
                else: raise ValueError('unknown tool')
            except Exception as exc:
                result = {'error': str(exc)}
            entry = {'tool_call_id': call['id'], 'arguments': call.get('function', {}).get('arguments'), 'result': result}
            transcript.append(entry)
            messages.append({'role': 'tool', 'tool_call_id': call['id'], 'content': json.dumps(result, ensure_ascii=False)})
        if calls >= max_calls:
            break
    if not experiment.runs:
        raise RuntimeError('agent produced no successful template execution: ' + json.dumps(transcript, ensure_ascii=False))
    return transcript


def make_experience(experiment, transcript, out, *, chat=deepseek):
    best = min(experiment.runs, key=lambda x: x['adapted'][METRIC])
    facts = {'dataset': 'eia930', 'horizon_hours': experiment.ledger.horizon,
             'event_time_utc': str(experiment.cutoff), 'evaluation_origins': len(experiment.indices),
             'history_origins': experiment.history, 'metric': METRIC, 'baseline_forecaster': 'frozen Chronos-2', 'runs': experiment.runs,
             'best_run': best, 'selection_used_same_evaluation': len(experiment.runs) > 1,
             'independent_validation': False, 'periodic_phase_if_used': 'UTC issue weekday',
             'limitation': 'Historical replay; evidence matures after evaluation. Multiple attempts, if any, use the same evaluation outcomes.'}
    prompt = {'role': 'Synthesize an OpenMLE experience card from these facts.', 'facts': facts,
              'instructions': ['Return JSON with an experience_card object containing concise natural-language strategy, evidence, applicability and limitations.',
                               'The baseline is frozen Chronos-2, not a periodic template. Mention weekday phase only if periodic_residual was used.',
                               'Do not claim outcome-dependent selection when selection_used_same_evaluation is false. Do not infer unsupported data properties.',
                               'Use only the supplied facts; describe failures or no improvement honestly. Do not include credentials or code.']}
    response = chat([{'role': 'user', 'content': json.dumps(prompt, ensure_ascii=False)}], tools=None)
    generated = json.loads(response['content'])
    if not isinstance(generated.get('experience_card'), dict):
        raise ValueError('DeepSeek response must contain experience_card object')
    # Preserve machine-verified evidence independently of the generated prose.
    payload = {'narrative': generated['experience_card'], 'verified_evidence': facts}
    maturity_ns = int(experiment.maturity.astype('int64'))
    request = {'task_id': f'eia930/chronos2/h{experiment.ledger.horizon}',
               'event': {'event_id': str(experiment.cutoff), 'cutoff_clock': maturity_ns + 1}}
    card = GlobalExperienceBoard.make_card(request, payload, share_globally=False, source_run_id=out.name)
    card['evidence_available_at_utc'] = str(experiment.maturity) + 'Z'
    card['evidence_protocol'] = 'retrospective_template_agent_rolling_feedback'
    card['generated_at_utc'] = datetime.now(timezone.utc).isoformat()
    card['historical_availability_is_simulated'] = True
    GlobalExperienceBoard(out / 'local_experience_board.jsonl').append(card)
    return card


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--event', required=True, help='Exact EIA daily forecast origin, UTC')
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--days', type=int, default=7)
    p.add_argument('--history', type=int, default=56)
    p.add_argument('--max-tool-calls', type=int, default=1)
    p.add_argument('--prefer-template', choices=AVAILABLE, help='Ask the agent to try this template when its inputs can be prepared')
    p.add_argument('--evidence-before', help='Require all evaluation labels to mature before this exclusive boundary')
    p.add_argument('--execute', action='store_true', help='Make paid DeepSeek calls and write a local card')
    args = p.parse_args()
    ledger, _, meta, _, _ = load_inputs()
    cutoff = timestamp(args.event)
    std, seasonal = causal_scales(cutoff)
    experiment = TemplateExperiment(ledger, cutoff, std, seasonal, days=args.days, history=args.history, evidence_before=args.evidence_before, channel_ids=meta['channel_ids'])
    preflight = {'event_utc': str(cutoff), 'evaluation_origins': [str(ledger.issue_times[i]) for i in experiment.indices],
                 'evidence_available_at_utc': str(experiment.maturity) + 'Z', 'history_origins': args.history,
                 'baseline': experiment.baseline, 'metric_scales': 'computed using panel causal inputs strictly before event',
                 'available_templates': list(AVAILABLE), 'max_tool_calls': args.max_tool_calls,
                 'evaluation': 'retrospective; earlier evaluation outcomes may enter later rolling histories when strictly mature'}
    print(json.dumps(preflight, indent=2), flush=True)
    if not args.execute:
        return
    evo_adapter.load_dotenv(SOURCE / '.env')
    if not os.environ.get('DEEPSEEK_API_KEY'):
        raise RuntimeError('DEEPSEEK_API_KEY is required')
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=False)
    (out / 'preflight.json').write_text(json.dumps(preflight, indent=2) + '\n')
    transcript = run_agent(experiment, max_calls=args.max_tool_calls, preferred_template=args.prefer_template)
    (out / 'tool_calls.json').write_text(json.dumps(transcript, indent=2, ensure_ascii=False) + '\n')
    card = make_experience(experiment, transcript, out)
    print(json.dumps({'card_id': card['card_id'], 'local_board': str(out / 'local_experience_board.jsonl')}, indent=2))


if __name__ == '__main__':
    main()
