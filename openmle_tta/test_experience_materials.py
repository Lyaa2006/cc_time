"""Prepare test-only, on-demand material for selected historical experiences."""
from pathlib import Path
import json
import shutil


def _inside(base, relative):
    base = Path(base).resolve()
    path = (base / relative).resolve()
    if not path.is_relative_to(base):
        raise ValueError('Experience artifact path escapes its source directory')
    return path


def prepare_test_experiences(retrieval, public_dir):
    """Expose summaries initially; copy selected probe code/reports for later reads."""
    selected = retrieval.get('selected', [])
    result = {'status': retrieval.get('status', 'complete' if selected else 'no_eligible_cards'),
              'selected': []}
    board = retrieval.get('board_path')
    for number, item in enumerate(selected, 1):
        attachment = item.get('linked_results', {})
        summary = attachment.get('narrative', '')
        if isinstance(summary, dict):
            summary = summary.get('strategy', '')
        if not isinstance(summary, str) or not summary.strip():
            raise ValueError('Selected experience has no natural-language summary')
        card_dir = Path(public_dir)/'experience'/f'card-{number:02d}'
        card_dir.mkdir(parents=True, exist_ok=False)
        index = []
        assembled = attachment.get('assembled_card')
        entries = attachment.get('probes') if assembled else attachment.get('experiences', [])
        if assembled:
            base = Path(assembled).resolve().parent
        elif board:
            # Original local boards are stored within their event output directory.
            base = Path(board).resolve().parent.parent
        else:
            base = None
        for entry in entries or []:
            if base is None:
                continue
            code_ref = entry.get('code') if assembled else entry.get('pipeline_dir')
            report_ref = entry.get('evaluation') if assembled else entry.get('report')
            if not assembled:
                # Legacy attachment paths are relative to the board directory.
                code_ref = str(Path('board')/code_ref) if code_ref else None
                report_ref = str(Path('board')/report_ref) if report_ref else None
            if not code_ref or not report_ref:
                continue
            code = _inside(base, code_ref)
            report = _inside(base, report_ref)
            if not code.is_dir() or not report.is_file():
                continue
            probe_dir = card_dir/f'probe-{int(entry["probe"]):03d}'
            probe_dir.mkdir()
            shutil.copytree(code, probe_dir/'code')
            shutil.copy2(report, probe_dir/'evaluation.json')
            index.append({'probe':int(entry['probe']),
                          'code':f'research-data/experience/card-{number:02d}/{probe_dir.name}/code/',
                          'evaluation':f'research-data/experience/card-{number:02d}/{probe_dir.name}/evaluation.json'})
        index_path = card_dir/'index.json'
        index_path.write_text(json.dumps({'probes': index}, ensure_ascii=False, indent=2)+'\n')
        result['selected'].append({'card_id':item['card_id'], 'summary':summary.strip(),
            'details':f'research-data/experience/card-{number:02d}/index.json',
            'available_probes':len(index)})
    return result
