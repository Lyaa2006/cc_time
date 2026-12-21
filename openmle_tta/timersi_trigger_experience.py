"""Prepare and retrieve EIA trigger experiences before the research agent."""
import argparse
from datetime import datetime, timezone
import json
import hashlib
import tempfile
from pathlib import Path

import numpy as np

from .eia_experience_retrieval import retrieve
from .online_ledger import timestamp
from .template_experience_cards import event_context
from search_improve.openworld_tta.global_experience_board import GlobalExperienceBoard

PROFILE_VERSION = 'external_context_prose_v5'


def prepare(*, cutoff, backbone, board_path, output_dir, simulated_history=False,
            statistical_weight=.5, max_cards=4, checkpoint=None, ledger=None, profile_generator=None, text_scorer=None,
            enable_retrieval=True):
    """Freeze the query before ranking; selected attachments are opened after ranking."""
    cut = timestamp(cutoff)
    if ledger is None:
        from .interfaces.test_ledger import load_inputs
        ledger, _, metadata, _, _ = load_inputs(backbone)
        if checkpoint and (not metadata.get('checkpoint') or Path(metadata['checkpoint']).resolve() != Path(checkpoint).resolve()):
            raise ValueError('forecast ledger checkpoint does not match the configured research backbone')
    if ledger.model_id != backbone or ledger.horizon != 24:
        raise ValueError('forecast ledger does not match the EIA backbone and h24 task')
    context = event_context(ledger, cut)
    context['profile_version'] = PROFILE_VERSION
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=False)
    if profile_generator is None:
        from .eia_train_trigger_profiles import generate_profile
        text, model, trace = generate_profile(context, str(cut) + 'Z', out, 'trigger', strict_cutoff=True)
        result = {'status': 'complete', 'profile': text, 'model': model, 'trace': trace.name}
        (out/'profile.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    else:
        result = profile_generator(str(cut) + 'Z', ledger.horizon, out/'profile.json')
    context['description'] = {'event': result.get('profile', '') if result.get('status') == 'complete' else ''}
    (out/'query_context.json').write_text(json.dumps(context, indent=2, ensure_ascii=False, allow_nan=False)+'\n')
    if enable_retrieval:
        retrieval = retrieve(GlobalExperienceBoard(Path(board_path)), context, cutoff=cut,
                             simulated_history=simulated_history, statistical_weight=statistical_weight,
                             max_cards=max_cards, text_scorer=text_scorer)
        retrieval['status'] = 'complete' if retrieval['selected'] else 'no_eligible_cards'
    else:
        retrieval = {'status':'disabled', 'selected':[], 'candidate_count':0}
    retrieval['profile_status'] = result.get('status', 'unknown')
    retrieval['board_path'] = str(Path(board_path).resolve())
    (out/'retrieval.json').write_text(json.dumps(retrieval, indent=2, ensure_ascii=False, allow_nan=False)+'\n')
    return {'profile': context['description']['event'], 'retrieval': retrieval}


def publish(*, board_path, query_path, results_path, evidence_available_at, source_run_id):
    """Publish an externally completed result, never at initial trigger time."""
    board_path = Path(board_path)
    context = json.loads(Path(query_path).read_text())
    results = json.loads(Path(results_path).read_text())
    if not isinstance(results, dict):
        raise ValueError('results attachment must be a JSON object')
    if context.get('profile_version') != PROFILE_VERSION or not context.get('description', {}).get('event'):
        raise ValueError('query must contain a generated trigger profile')
    cut = timestamp(context['cutoff_time_utc'])
    maturity = timestamp(evidence_available_at)
    now = np.datetime64(datetime.now(timezone.utc).replace(tzinfo=None), 'ns')
    if maturity <= cut or maturity > now:
        raise ValueError('result evidence must mature after the trigger and no later than now')
    task = context['task']
    request = {'task_id': f"{task['dataset']}/{task['backbone']}/h{task['horizon_hours']}",
               'event': {'event_id': str(cut), 'cutoff_clock': int(maturity.astype('int64')) + 1}}
    card = GlobalExperienceBoard.make_card(request, {'retrieval_context': context}, share_globally=False,
                                           source_run_id=source_run_id)
    board_path.parent.mkdir(parents=True, exist_ok=True)
    attachment = 'linked_results_' + card['card_id'] + '.json'
    card.update(evidence_available_at_utc=str(maturity)+'Z', generated_at_utc=datetime.now(timezone.utc).isoformat(),
                linked_results_ref=attachment)
    target = board_path.parent/attachment
    if target.exists():
        if json.loads(target.read_text()) != results:
            raise ValueError('existing attachment does not match')
    else:
        with target.open('x') as handle:
            json.dump(results, handle, indent=2, ensure_ascii=False, allow_nan=False)
            handle.write('\n')
    return card, GlobalExperienceBoard(board_path).append(card)


def publish_template_report(*, board_path, query_path, report_path, source_run_id, library_root, top_k=3):
    """Publish only rule-rendered top template results; keep full audit separate."""
    from .cold_start_templates import _digest
    from .rule_template_experience import summarize
    report_path, library_root = Path(report_path), Path(library_root)
    report = json.loads(report_path.read_text())
    context = json.loads(Path(query_path).read_text())
    if report.get('task') != context.get('task'):
        raise ValueError('evaluation task must match the trigger query task')
    library_digest = _digest(library_root)
    if report.get('library_sha256') != library_digest:
        raise ValueError('evaluation library_sha256 must match the template source snapshot')
    attachment, audit = summarize(report, library_root=library_root, top_k=top_k)
    if not attachment['experiences']:
        raise ValueError('no successfully scored templates to publish')
    evaluation = report['evaluation']
    cut = timestamp(context['cutoff_time_utc'])
    start, end = timestamp(evaluation['start_utc']), timestamp(evaluation['end_exclusive_utc'])
    last = timestamp(evaluation.get('last_origin_utc', evaluation['end_exclusive_utc']))
    maturity = timestamp(evaluation['evidence_available_at_utc'])
    if start < cut or end <= start or last < start or last > end or maturity < last:
        raise ValueError('evaluation must follow the trigger and mature no earlier than its last origin')
    attachment['library_sha256'] = library_digest
    attachment['source_report_sha256'] = hashlib.sha256(report_path.read_bytes()).hexdigest()
    with tempfile.TemporaryDirectory(prefix='rule-card-') as tmp:
        path = Path(tmp) / 'attachment.json'
        path.write_text(json.dumps(attachment, ensure_ascii=False, allow_nan=False))
        card, added = publish(board_path=board_path, query_path=query_path, results_path=path,
                              evidence_available_at=evaluation['evidence_available_at_utc'], source_run_id=source_run_id)
    audit_path = Path(board_path).parent / ('template_evaluation_audit_' + card['card_id'] + '.json')
    audit['source_report_sha256'] = attachment['source_report_sha256']
    audit['library_sha256'] = library_digest
    if audit_path.exists():
        if json.loads(audit_path.read_text()) != audit:
            raise ValueError('existing evaluation audit differs')
    else:
        with audit_path.open('x', encoding='utf-8') as handle:
            json.dump(audit, handle, indent=2, ensure_ascii=False, allow_nan=False)
            handle.write('\n')
    return card, added


def main():
    parser = argparse.ArgumentParser(description='Add a completed, mature result to an experience board.')
    parser.add_argument('--board', type=Path, required=True)
    parser.add_argument('--query', type=Path, required=True, help='trigger-experience/query_context.json from the run')
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument('--results', type=Path, help='Completed experiment result JSON (legacy attachment)')
    inputs.add_argument('--template-report', type=Path, help='Mature template_evaluation.v1 report')
    parser.add_argument('--evidence-available-at', help='Actual maturity time of all result evidence (legacy --results)')
    parser.add_argument('--source-run-id', required=True)
    parser.add_argument('--library-root', type=Path, default=Path('my_method_lib'), help='Exact evaluated template source snapshot')
    parser.add_argument('--top-k', type=int, default=3, help='Maximum number of distinct templates in the card')
    args = parser.parse_args()
    if args.template_report:
        if args.evidence_available_at: parser.error('template report declares its own evidence availability')
        card, added = publish_template_report(board_path=args.board, query_path=args.query,
            report_path=args.template_report, source_run_id=args.source_run_id,
            library_root=args.library_root, top_k=args.top_k)
    else:
        if not args.evidence_available_at: parser.error('--results requires --evidence-available-at')
        card, added = publish(board_path=args.board, query_path=args.query, results_path=args.results,
                              evidence_available_at=args.evidence_available_at, source_run_id=args.source_run_id)
    print(json.dumps({'card_id': card['card_id'], 'added': added, 'board': str(args.board)}, ensure_ascii=False))


if __name__ == '__main__':
    main()
