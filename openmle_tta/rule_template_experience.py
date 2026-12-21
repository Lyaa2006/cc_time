"""Create deterministic, top-ranked template experience from mature evaluations.

All candidate scores must be comparable on the report's one declared evaluation
cohort. Template descriptions are literal declarations in each source file; no
template code is executed. The full report stays outside the agent attachment.
"""
from __future__ import annotations

import ast
import json
import math
from pathlib import Path

SCHEMA = 'template_evaluation.v1'


def _template_rule(root, name):
    if not isinstance(name, str) or not name.isidentifier() or name.startswith('_'):
        raise ValueError('invalid template name')
    path = Path(root) / 'pipeline' / (name + '.py')
    tree = ast.parse(path.read_text(encoding='utf-8'), filename=str(path))
    declarations = [node.value for node in tree.body if isinstance(node, ast.Assign)
                    and any(isinstance(t, ast.Name) and t.id == 'EXPERIENCE' for t in node.targets)]
    if len(declarations) != 1:
        raise ValueError(f'{name}: exactly one literal EXPERIENCE declaration is required')
    rule = ast.literal_eval(declarations[0])
    if not isinstance(rule, dict) or set(rule) != {'mechanism', 'caveat'} or any(
            not isinstance(v, str) or not v.strip() for v in rule.values()):
        raise ValueError(f'{name}: EXPERIENCE needs mechanism and caveat strings')
    return rule


def _finite(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f'{name} must be a finite number')
    return float(value)


def summarize(report, *, library_root, top_k=3):
    """Return a natural-language attachment and a separate complete audit."""
    if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k < 1:
        raise ValueError('top_k must be a positive integer')
    if not isinstance(report, dict) or report.get('schema_version') != SCHEMA:
        raise ValueError('expected template_evaluation.v1 report')
    task, evaluation, rows = report.get('task'), report.get('evaluation'), report.get('candidates')
    if not isinstance(task, dict) or not isinstance(evaluation, dict) or not isinstance(rows, list):
        raise ValueError('task, evaluation and candidates are required')
    for key in ('dataset', 'backbone', 'horizon_hours'):
        if not task.get(key): raise ValueError('task.' + key + ' is required')
    for key in ('cohort_id', 'start_utc', 'end_exclusive_utc', 'evidence_available_at_utc', 'metric'):
        if not isinstance(evaluation.get(key), str) or not evaluation[key].strip():
            raise ValueError('evaluation.' + key + ' is required')
    direction = evaluation.get('direction')
    if direction not in ('minimize', 'maximize'):
        raise ValueError('evaluation.direction must be minimize or maximize')
    baseline = _finite(evaluation.get('baseline_score'), 'baseline_score')
    if baseline <= 0:
        raise ValueError('baseline_score must be positive for relative comparison')
    if not isinstance(evaluation.get('origin_count'), int) or isinstance(evaluation['origin_count'], bool) or evaluation['origin_count'] < 1:
        raise ValueError('positive origin_count is required')
    best, excluded, seen, ties, support = {}, [], set(), {}, {}
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get('template'), str):
            raise ValueError('every candidate needs a template name')
        name, status = row['template'], row.get('status')
        if status != 'complete':
            if status not in ('failed', 'blocked', 'invalid'):
                raise ValueError('candidate status must be complete, failed, blocked or invalid')
            excluded.append({'template': name, 'status': status})
            continue
        if row.get('cohort_id') != evaluation['cohort_id']:
            raise ValueError('cannot compare candidates from different evaluation cohorts')
        params = row.get('parameters')
        if not isinstance(params, dict) or any(not isinstance(k, str) for k in params):
            raise ValueError('candidate parameters must be a JSON object')
        try:
            canonical = json.dumps(params, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(',', ':'))
        except (TypeError, ValueError) as exc:
            raise ValueError('parameters must be finite JSON values') from exc
        key = (name, canonical)
        if key in seen: raise ValueError('duplicate template and parameter setting')
        seen.add(key)
        if 'initial_available_origins' in row:
            count = row['initial_available_origins']
            if isinstance(count, bool) or not isinstance(count, int) or count < 0:
                raise ValueError('initial_available_origins must be a nonnegative integer')
            support[key] = count
        score = _finite(row.get('score'), 'candidate score')
        # Resolve every successful template, even those outside top-k; new templates
        # need to explicitly author their own description before admission.
        rule = _template_rule(library_root, name)
        rank = (score if direction == 'minimize' else -score, canonical)
        if name not in best or rank[0] < best[name][0][0]:
            best[name] = (rank, params, score, rule)
            ties[name] = [(canonical, params)]
        elif rank[0] == best[name][0][0]:
            ties[name].append((canonical, params))
            if rank < best[name][0]: best[name] = (rank, params, score, rule)
    ranked = sorted(best.items(), key=lambda item: (item[1][0][0], item[0], item[1][0][1]))
    experiences = []
    for name, (_, params, score, rule) in ranked[:top_k]:
        change = (baseline - score) / baseline if direction == 'minimize' else (score - baseline) / baseline
        tied_params = [p for _, p in sorted(ties[name], key=lambda x:x[0])]
        params_text = json.dumps(tied_params if len(tied_params)>1 else params, sort_keys=True, ensure_ascii=False, allow_nan=False)
        label = 'improved' if change > 0 else 'worsened' if change < 0 else 'matched'
        summary = (f"{rule['mechanism']} On the declared {evaluation['origin_count']}-origin evaluation, "
                   f"{evaluation['metric']} {label} relative to Raw by {abs(change)*100:.2f}% "
                   f"(Raw {baseline:.6g}, candidate {score:.6g}; {direction}). "
                   f"{'Tied best' if len(tied_params)>1 else 'Best'} tested parameters: {params_text}. {rule['caveat']} "
                   'The parameters were selected on this evaluation; this is not independent confirmation.')
        support_records = [{'parameters': p, 'initial_available_origins': support[(name, canonical)]}
                           for canonical, p in sorted(ties[name], key=lambda x:x[0]) if (name, canonical) in support]
        if support_records:
            summary += ' Initial mature origin counts for best settings: ' + json.dumps(support_records, ensure_ascii=False, sort_keys=True) + '.'
        experiences.append({'template': name, 'summary': summary, 'best_tested_parameters': params,
                            'tied_best_tested_parameters': tied_params, 'initial_support': support_records,
                            'score': score, 'relative_improvement': change})
    public_evaluation = {k: evaluation[k] for k in ('cohort_id', 'start_utc', 'end_exclusive_utc',
                         'evidence_available_at_utc', 'origin_count', 'metric', 'direction', 'baseline_score')}
    if 'last_origin_utc' in evaluation:
        public_evaluation['last_origin_utc'] = evaluation['last_origin_utc']
    attachment = {'schema_version': 'rule_template_experience.v1', 'task': task,
                  'evaluation': public_evaluation, 'selection': {'top_k': top_k, 'ranked_templates': len(ranked),
                  'successful_configurations': len(seen), 'excluded_configurations': len(excluded),
                  'rule': 'best tested configuration per template, then top distinct templates',
                  'warning': 'selection uses the reported evaluation; do not interpret as independent test evidence'},
                  'experiences': experiences}
    audit = {'source_report': report, 'excluded': excluded,
             'ranked_templates': [{'template': n, 'score': v[2], 'parameters': v[1]} for n, v in ranked]}
    return attachment, audit
