"""Generate a natural-language, evidence-linked train probe experience card."""
import json
from pathlib import Path
from .template_agent_experience import deepseek
from .timersi_trigger_experience import publish

SUMMARY_PROMPT = Path(__file__).resolve().parents[1] / 'prompts/experience_summary.txt'


def summarize_experience(evidence, limitations, *, chat=deepseek):
    """Use the train experience prompt for any stage with completed evidence."""
    prompt = {'task': 'Write an experience card for a future forecasting agent.', 'evidence': evidence,
              'evidence_limitations': limitations,
              'instructions': SUMMARY_PROMPT.read_text(encoding='utf-8').splitlines()}
    response = chat([{'role':'user', 'content':json.dumps(prompt, ensure_ascii=False)}], tools=None)
    narrative = response.get('content')
    if not isinstance(narrative, str) or not narrative.strip():
        raise ValueError('experience summary must be non-empty text')
    return narrative.strip()


def write_card(out, reports, board_path, *, chat=deepseek):
    out = Path(out)
    if not reports: raise ValueError('no evaluated probes')
    import ast
    import re
    details = []
    for report in reports:
        candidate = report['candidate']
        if not re.fullmatch(r'e000_candidate_\d{3}', candidate):
            raise ValueError('invalid evaluated candidate name')
        number = int(candidate.rsplit('_', 1)[1])
        relative = f'session/research/iterations/e000-iter-{number:03d}'
        folder = out/relative
        hypothesis = folder/'HYPOTHESIS.md'
        if not hypothesis.is_file():
            hypothesis = folder/'notes/HYPOTHESIS.md'
        code = folder/'code/candidate.py'
        try:
            description = ast.get_docstring(ast.parse(code.read_text())) or ''
        except (OSError, SyntaxError, UnicodeError):
            description = ''
        details.append({'probe':number, 'candidate':candidate,
                        'hypothesis': hypothesis.read_text() if hypothesis.exists() else '',
                        'pipeline_description':description[:4000],
                        'candidate_sha256':report['candidate_sha256'], 'windows':report['windows'],
                        'pipeline_dir':f'../{relative}/code',
                        'report':f'../evaluations/{candidate}/report.json'})
    narrative = summarize_experience(details, reports[0]['limitations'], chat=chat)
    attachment = {'schema_version':'openmle.train_probe_experience.v1', 'narrative':narrative,
                  'experiences':details, 'limitations':reports[0]['limitations']}
    result = out/'experience_results.json'; result.write_text(json.dumps(attachment, indent=2, ensure_ascii=False, allow_nan=False)+'\n')
    # The input board is read-only. Publish to this run's own board for later explicit use.
    local_board = out/'board/experience_board.jsonl'
    card, added = publish(board_path=local_board, query_path=out/'session/trigger-experience/query_context.json',
        results_path=result, evidence_available_at=reports[0]['evidence_available_at_utc'], source_run_id=out.name)
    (out/'card.json').write_text(json.dumps({'card':card, 'added':added, 'input_board':str(Path(board_path).resolve())}, indent=2, ensure_ascii=False)+'\n')
    return card
