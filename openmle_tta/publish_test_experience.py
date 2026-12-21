"""Build a test-stage experience from a selected pipeline and mature 28-day evidence."""
import argparse
import ast
import hashlib
import json
import re
import shutil
from pathlib import Path
import numpy as np
from .evo_adapter import load_dotenv
from .online_ledger import timestamp
from .template_agent_experience import deepseek
from .timersi_trigger_experience import publish
from search_improve.openworld_tta.global_experience_board import GlobalExperienceBoard

PROMPT=Path(__file__).resolve().parents[1]/'prompts/test_experience_summary.txt'


def prepare_evidence(research, report, before=None):
    research=Path(research); report=Path(report)
    finished=json.loads((research/'finished.json').read_text())
    selected=finished['selected']
    if selected != 'raw' and not re.fullmatch(r'e000_candidate_\d{3}',selected):
        raise ValueError('selected program is neither Raw nor a completed probe')
    result=json.loads(report.read_text());window=result['windows']['28']
    if window['origins'] != 28:
        raise ValueError('28-day window is incomplete')
    available=timestamp(window['end_inclusive'])+np.timedelta64(24,'h')
    if before is not None and available >= timestamp(before):
        raise ValueError('28-day evidence has not matured strictly before next trigger')
    if selected == 'raw':
        from timersi_u1.core import RAW
        selected_code=Path(result['candidate'])
        if selected_code.read_text() != RAW:
            raise ValueError('Raw replay must use the unchanged backbone program')
    else:
        selected_code=research/'research/iterations'/('e000-iter-'+selected.rsplit('_',1)[1])/'code/candidate.py'
    digest=hashlib.sha256(selected_code.read_bytes()).hexdigest()
    if result['candidate_sha256'] != digest:
        raise ValueError('replay report is not for the selected candidate')
    probes=[]
    for feedback in sorted((research/'research/iterations').glob('*/R-FEEDBACK.json')):
        row=json.loads(feedback.read_text())
        if row.get('status')!='complete':continue
        for name, score in row.get('results',{}).items():
            code=feedback.parent/'code/candidate.py'
            description=ast.get_docstring(ast.parse(code.read_text())) or ''
            probes.append({'candidate':name,'research_point_objective':score['point_objective'],
                'research_nMAE':score['nMAE'],'research_nMSE':score['nMSE'],'pipeline_description':description})
    if selected != 'raw' and selected not in [x['candidate'] for x in probes]:raise ValueError('selected probe has no feedback')
    notes_dir=research/'research/epochs/e000/agent-session/workspace/notes'
    notes={p.name:p.read_text(encoding='utf-8') for p in sorted(notes_dir.glob('*.md')) if p.is_file()}
    return {'published_candidate':selected,'research_probes':probes,'research_notes':notes,'published_28day':window,
            'evidence_available_at_utc':str(available)+'Z',
            'limitations':['Retrospective replay, not actual historical deployment.','Only the selected candidate has post-publication evaluation.',
              'Weather component attribution is not isolated.','Historical source timestamps and publication assumptions remain subject to verification.']}


def main():
    p=argparse.ArgumentParser();p.add_argument('--research',type=Path,required=True);p.add_argument('--report',type=Path,required=True)
    p.add_argument('--base-board',type=Path,required=True);p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--before',help='Optional next trigger cutoff; evidence must mature strictly before it')
    p.add_argument('--adapted-code-root',type=Path,help='Coordinate-API compatible probe copies')
    args=p.parse_args();evidence=prepare_evidence(args.research,args.report,args.before)
    out=args.output_dir.resolve();out.mkdir(parents=True,exist_ok=False)
    load_dotenv(Path('/mnt/lyaa/time_series/.env'))
    request={'task':'Summarize experience for future forecasting research','instructions':PROMPT.read_text(), 'evidence':evidence}
    (out/'summary_input.json').write_text(json.dumps(request,ensure_ascii=False,indent=2)+'\n')
    response=deepseek([{'role':'user','content':json.dumps(request,ensure_ascii=False)}],tools=None)
    narrative=response.get('content')
    if not isinstance(narrative,str) or not narrative.strip():raise ValueError('experience summary must be non-empty text')
    (out/'experience.txt').write_text(narrative.strip()+'\n')
    source=args.base_board.resolve().parent; shutil.copytree(source,out/'board')
    board=out/'board'/args.base_board.name
    assembled=out/'experience';assembled.mkdir(); probes=[]
    for item in evidence['research_probes']:
        name=item['candidate'];idx=int(name.rsplit('_',1)[1]);folder=args.research/'research/iterations'/f'e000-iter-{idx:03d}'
        target=assembled/'probes'/f'probe-{idx:03d}';target.mkdir(parents=True)
        shutil.copytree(folder/'code',target/'original_code')
        adapted=args.adapted_code_root/f'e000-iter-{idx:03d}'/'code' if args.adapted_code_root else None
        shutil.copytree(adapted if adapted and adapted.is_dir() else folder/'code',target/'code')
        feedback=json.loads((folder/'R-FEEDBACK.json').read_text())
        selected=(name==evidence['published_candidate'])
        detail={'research_feedback':feedback,'published_28day':evidence['published_28day'] if selected else None,
                'note':'Coordinate API code is a transport adaptation of the evaluated original.' if adapted else None}
        (target/'evaluation.json').write_text(json.dumps(detail,ensure_ascii=False,indent=2)+'\n')
        probes.append({'probe':idx,'candidate':name,'code':f'probes/probe-{idx:03d}/code/',
                       'evaluation':f'probes/probe-{idx:03d}/evaluation.json'})
    (assembled/'card.json').write_text(json.dumps({'probes':probes},indent=2)+'\n')
    attachment={'narrative':narrative.strip(),'probes':probes,'assembled_card':str((assembled/'card.json').resolve()),
                'limitations':evidence['limitations'],'evidence_available_at_utc':evidence['evidence_available_at_utc']}
    results=out/'experience_results.json';results.write_text(json.dumps(attachment,ensure_ascii=False,indent=2)+'\n')
    card,added=publish(board_path=board,query_path=args.research/'trigger-experience/query_context.json',results_path=results,
        evidence_available_at=evidence['evidence_available_at_utc'],source_run_id=args.research.name)
    (out/'card.json').write_text(json.dumps({'card':card,'added':added,'board':str(board)},ensure_ascii=False,indent=2)+'\n')
    print('card_id',card['card_id'],'added',added,'board_count',len(GlobalExperienceBoard(board).cards()),flush=True)
    print(narrative,flush=True)

if __name__=='__main__':main()
