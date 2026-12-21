"""Two-branch retrieval for EIA event cards, with explicit replay semantics."""
from __future__ import annotations

import argparse
import json
import math
import tempfile
from pathlib import Path

import numpy as np

from search_improve.openworld_tta.global_experience_board import GlobalExperienceBoard
from .online_ledger import timestamp
from .template_experience_cards import event_context, load_linked_results


def build_test_context(ledger, cutoff, channel_ids, *, chat=None):
    """Build the same statistics and LLM-described trigger facts as event cards."""
    from . import all_template_experience as templates
    from .template_agent_experience import channel_reference, deepseek
    from .template_events import EVENT_FIELDS, prepare_event_groups
    from .template_features import WEATHER_FIELD_UNITS, WEATHER_MODELS
    from .template_experience_cards import summarize_context, fallback_context

    chat = chat or deepseek
    cutoff = timestamp(cutoff)
    index = int(np.searchsorted(ledger.issue_times, cutoff))
    if index >= len(ledger.issue_times) or ledger.issue_times[index] != cutoff:
        raise ValueError('cutoff must be a forecast origin')
    context = event_context(ledger, cutoff)
    reference = channel_reference(channel_ids)
    report = {'event': str(cutoff), 'results': {'event_residual': {}}}
    audit = {}
    # Existing plan helpers use deepseek directly; the injectable chat is used
    # for the final summarization, while plan helpers are independently mockable.
    with tempfile.TemporaryDirectory(prefix='eia-test-context-') as tmp:
        tmp = Path(tmp)
        try:
            prompt = {'event_time': str(cutoff), 'channel_ids': channel_ids, 'channel_reference': reference,
                      'available_weather_fields': WEATHER_FIELD_UNITS, 'available_models': WEATHER_MODELS,
                      'task': 'Choose weather variables and archived forecast model priority for this date and map channels to representative locations. Return JSON with fields, models and groups lists. Each group has channels, latitude, longitude, location_description, mapping_basis. Use reference metadata as evidence but note it is current reporting metadata, not a verified historical service-area map. Group geographically close authorities, omit channels when location is uncertain. Do not invent IDs; mark uncertainty.'}
            plan, prepared = templates.prepare_weather_with_agent(prompt, ledger, [index], channel_ids, tmp / 'weather_plan.json')
            info = prepared['audit']
            values = prepared['values'][int(cutoff.astype('int64'))]
            report['weather_at_trigger'] = {'forecast_issue_time_utc': str(cutoff) + 'Z',
                'features': info['fields'], 'unavailable_features': info['unavailable_fields'],
                'forecast_horizon_hours': ledger.horizon,
                'availability': '48-hour lead and six-hour publication delay assumed; actual publication not independently verified',
                'groups': [{'location': g['location_description'], 'channel_count': len(g['channels']),
                            'forecast_summary': {field: {'value': float(np.sum(values[channel_ids.index(g['channels'][0]), :, k])) if field in ('precipitation', 'rain', 'snowfall') else float(np.mean(values[channel_ids.index(g['channels'][0]), :, k])),
                                                         'aggregation': 'sum' if field in ('precipitation', 'rain', 'snowfall') else 'mean', 'unit': WEATHER_FIELD_UNITS[field]}
                                                 for k, field in enumerate(info['fields'])}} for g in info['groups']],
                'limitation': 'Agent-proposed representative locations are unverified and may poorly represent some channels.'}
            audit['weather'] = {'status': 'completed', 'coverage': info, 'plan': plan}
        except Exception as exc:
            audit['weather'] = {'status': 'unavailable', 'error': str(exc)}
            plan_path = tmp / 'weather_plan.json'
            if plan_path.exists():
                audit['weather']['attempts'] = json.loads(plan_path.read_text()).get('attempts', [])
        try:
            prompt = {'channel_ids': channel_ids, 'channel_reference': reference, 'available_event_fields': EVENT_FIELDS,
                      'task': 'Select issue-time calendar event indicators and map channels to appropriate IANA timezone and jurisdiction groups. Return JSON with fields and groups. Each group requires channels, timezone, jurisdiction, mapping_basis. Use reference metadata as a clue, not verified historical local time: a reporting zone may differ from local civil time. Jurisdiction must be US for US federal holiday indicator. Map only defensible channels; unmapped channels stay unchanged. Mark uncertainty; do not invent external events.'}
            validator = lambda p: prepare_event_groups(ledger, [], channel_ids, p['groups'], fields=p['fields'])
            plan = templates.make_plan(prompt, validator, tmp / 'event_plan.json')
            review = {'task': 'Review the proposed timezone and jurisdiction groups against the supplied reporting reference. Correct unsupported assignments where possible; omit uncertain channels. Reporting zones are clues, not necessarily local civil zones. Return the full corrected JSON with fields and groups.', 'channel_reference': reference, 'proposed_plan': plan}
            plan = templates.make_plan(review, validator, tmp / 'event_plan_review.json')
            prepared = prepare_event_groups(ledger, [index], channel_ids, plan['groups'], fields=plan['fields'])
            values = prepared['values'][int(cutoff.astype('int64'))]
            report['event_at_trigger'] = {'forecast_issue_time_utc': str(cutoff) + 'Z', 'feature': 'known target-time local calendar indicators',
                'fields': plan['fields'], 'groups': [{'timezone': g['timezone'], 'jurisdiction': g['jurisdiction'], 'channels': g['channels'],
                    'active_fields': [field for k, field in enumerate(plan['fields']) if np.any(values[channel_ids.index(g['channels'][0]), :, k] > 0)]} for g in plan['groups']],
                'limitation': 'Channel timezone and jurisdiction are unverified agent-proposed mappings; federal observed holiday applies to federal employees.'}
            audit['event'] = {'status': 'completed', 'coverage': prepared['audit'], 'plan': plan}
        except Exception as exc:
            audit['event'] = {'status': 'unavailable', 'error': str(exc)}
    try:
        context['description'], facts = summarize_context(report, context, chat=chat)
        audit['summary'] = {'status': 'completed', 'input_facts': facts, 'description': context['description']}
    except Exception as exc:
        context['description'] = fallback_context(report, context)
        if report.get('event_at_trigger'):
            groups = report['event_at_trigger']['groups']
            active = sorted({field for group in groups for field in group['active_fields']})
            context['description']['event'] = ('Known target-time local calendar indicators: ' + ', '.join(active) if active else 'No active target-time local calendar indicators in mapped groups.') + ' Channel timezone mappings are unverified.'
        audit['summary'] = {'status': 'fallback', 'error': str(exc), 'description': context['description']}
    return context, audit


def _features(context):
    stats = context['statistics']
    values = {}
    for name, item in stats['features'].items():
        value = item.get('value' if name == 'affected_channel_fraction' else 'median')
        if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and item.get('valid_channels', 0) > 0:
            values[name] = float(value)
    for axis, value in stats.get('annual_position', {}).items():
        if axis in ('sin', 'cos') and isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
            values['annual_position_' + axis] = float(value)
    return values


def _ranks(scores, reverse=True):
    """Tie-aware percentile ranks; larger is better, including for a singleton."""
    ordered = sorted(scores.values(), reverse=reverse)
    n = len(ordered)
    return {key: (1.0 if n == 1 else 1 - (ordered.index(value) + ordered.count(value) / 2 - .5) / (n - 1))
            for key, value in scores.items()}


def retrieve(board, context, *, cutoff, simulated_history=False, statistical_weight=0.5,
             max_cards=4, text_scorer=None):
    """Retrieve same-task cards; result attachments are opened only after ranking.

    Text scorer receives only descriptions and IDs. It must score every card.
    """
    if not 0 <= statistical_weight <= 1 or max_cards < 1:
        raise ValueError('invalid weight or max_cards')
    cut = timestamp(cutoff)
    task = context['task']
    task_id = f"{task['dataset']}/{task['backbone']}/h{task['horizon_hours']}"
    query_features = _features(context)
    if not query_features:
        raise ValueError('query has no usable statistical features')
    candidates = []
    for card in board.cards():
        try:
            c = card['card']['retrieval_context']
            if card['task_id'] != task_id or c['task'] != task:
                continue
            if context.get('profile_version') is not None and c.get('profile_version') != context['profile_version']:
                continue
            if int(card['available_after_cutoff']) > int(cut.astype('int64')):
                continue
            if timestamp(card['evidence_available_at_utc']) >= cut:
                continue
            if not simulated_history and timestamp(card['generated_at_utc']) > cut:
                continue
            if c['statistics']['schema_version'] != context['statistics']['schema_version'] or c['statistics']['config'] != context['statistics']['config']:
                continue
            features = _features(c)
            if not set(query_features) <= set(features):
                continue
            candidates.append((card, c, features))
        except (KeyError, TypeError, ValueError, OverflowError):
            continue
    if not candidates:
        return {'candidate_count': 0, 'selected': [], 'simulated_history': simulated_history}
    # Robust, candidate-only scale, with a fixed floor for constant dimensions.
    scales = {}
    for name in query_features:
        values = np.array([f[name] for _, _, f in candidates])
        scales[name] = max(float(np.median(np.abs(values - np.median(values))) * 1.4826), 1e-6)
    distances = {card['card_id']: float(np.mean([min(abs(f[k] - v) / scales[k], 10.0) for k, v in query_features.items()]))
                 for card, _, f in candidates}
    stat_rank = _ranks(distances, reverse=False)
    def usable(value):
        return isinstance(value, str) and value.strip().lower() not in ('', 'unknown', 'unavailable', 'not available', 'none', 'null')
    dimensions = {card['card_id']: [k for k in ('calendar', 'weather', 'event', 'profile')
                  if usable(context['description'].get(k)) and usable(c['description'].get(k))]
                  for card, c, _ in candidates}
    descriptions = [{'card_id': card['card_id'], 'card': {'description': c['description']}}
                    for card, c, _ in candidates if dimensions[card['card_id']]]
    scorer = text_scorer or (lambda query, cards: GlobalExperienceBoard._local_kev_scores(query, cards, pairwise_context=True))
    text_scores = scorer({'description': context['description']}, descriptions) if descriptions else {}
    ids = {c['card_id'] for c in descriptions}
    if set(text_scores) != ids or any(not isinstance(v, (int, float)) or not math.isfinite(v) or not 0 <= v <= 1 for v in text_scores.values()):
        raise ValueError('text scorer must return a finite score in [0, 1] for every candidate')
    text_rank = _ranks(text_scores)
    def combined(cid):
        return (statistical_weight * stat_rank[cid] + (1-statistical_weight) * text_rank[cid]) if cid in text_rank else stat_rank[cid]
    ordered = sorted(candidates, key=lambda x: (-combined(x[0]['card_id']), x[0]['card_id']))
    selected = []
    for card, _, _ in ordered[:max_cards]:
        cid = card['card_id']
        selected.append({'card_id': cid, 'score': combined(cid),
                         'statistical_distance': distances[cid], 'statistical_rank': stat_rank[cid],
                         'text_score': text_scores.get(cid), 'text_rank': text_rank.get(cid), 'comparable_text_fields': dimensions[cid],
                         'card': card, 'linked_results': load_linked_results(board.path, card)})
    return {'candidate_count': len(candidates), 'simulated_history': simulated_history,
            'statistical_weight': statistical_weight, 'features': sorted(query_features), 'selected': selected}


def retrieve_trigger_request(ledger, channel_ids, board, *, cutoff, decision, request,
                             simulated_history=False, statistical_weight=.5, max_cards=4,
                             context_builder=build_test_context, text_scorer=None):
    """Handle a scheduler-approved Trigger request at its own forecast origin."""
    if type(request) is not bool or not request:
        return {'status': 'skipped', 'reason': 'no scheduler request'}
    if not decision.get('trigger'):
        raise ValueError('scheduler request requires a positive trigger candidate')
    context, audit = context_builder(ledger, cutoff, channel_ids)
    result = retrieve(board, context, cutoff=cutoff, simulated_history=simulated_history,
                      statistical_weight=statistical_weight, max_cards=max_cards, text_scorer=text_scorer)
    return {'status': 'completed', 'trigger_cutoff': str(timestamp(cutoff)) + 'Z',
            'trigger_decision': dict(decision), 'query_context': context, 'context_audit': audit,
            'retrieval': result}


def main():
    from .eia_fixed_ablation import load_inputs, START, SOURCE
    from . import evo_adapter
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--event', required=True, help='test cutoff in UTC')
    parser.add_argument('--board', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--description', type=Path, help='override automatic text generation with a JSON object of pre-cutoff descriptions')
    parser.add_argument('--simulated-history', action='store_true', help='ignore actual card creation time for retrospective replay')
    parser.add_argument('--statistical-weight', type=float, default=0.5)
    parser.add_argument('--max-cards', type=int, default=4)
    args = parser.parse_args()
    cutoff = timestamp(args.event)
    if cutoff < START:
        parser.error('event must be in the EIA test period')
    ledger, _, meta, _, _ = load_inputs()
    if cutoff not in ledger.issue_times:
        parser.error('event must be a test forecast origin')
    if args.description:
        context = event_context(ledger, cutoff)
        description = json.loads(args.description.read_text())
        if not isinstance(description, dict) or any(k not in ('calendar', 'weather', 'event', 'external_events') or not isinstance(v, str) for k, v in description.items()):
            parser.error('description must contain only text description fields')
        context['description'] = description
        context_audit = {'summary': {'status': 'caller_supplied'}}
    else:
        evo_adapter.load_dotenv(SOURCE / '.env')
        context, context_audit = build_test_context(ledger, cutoff, meta['channel_ids'])
    audit_path = args.output.with_name(args.output.name + '.context.json')
    audit_path.write_text(json.dumps({'query_context': context, 'context_audit': context_audit}, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    result = retrieve(GlobalExperienceBoard(args.board), context, cutoff=cutoff, simulated_history=args.simulated_history,
                      statistical_weight=args.statistical_weight, max_cards=args.max_cards)
    result['query_context'] = context
    result['context_audit'] = context_audit
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    print(f"selected {len(result['selected'])} of {result['candidate_count']} candidates: {args.output}")


if __name__ == '__main__':
    main()
