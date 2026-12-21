"""Retrospective two-branch EIA online trigger, search, publication and memory loop."""
import argparse
from collections import deque
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np
import torch

from .interfaces.test_ledger import load_inputs
from .interfaces.datasets import load_panel
from .interfaces.backbones import checkpoint_for, make_tools
from .timersi_full_history import FullBaselineHistory
from .timersi_online_state import PersistentPipelineRunner
from trigger_fase.eia_fixed_trigger import EIAFixedTrigger, EIARequestCooldown
from trigger_fase.sparse_eia import test_records
from timersi_u1.core import ProgramBank
from timersi_u1.data import View

ROOT = Path(__file__).resolve().parents[1]
FIRST = '2025-11-15'
SEEDS = {
    'with': {'second':'2026-01-05', 'iteration':'000'},
    'without': {'second':'2026-01-04', 'iteration':'001'},
}
PRIOR = ROOT/'outputs/timesfm_test_first_ablation_{group}_56day_20261219/predictions'
SECOND_RESEARCH = ROOT/'outputs/timesfm_test_next_four_20261220/{group}-backbone'
SECOND_REPLAY = ROOT/'outputs/timesfm_test_next_four_replay_20261220/{group}-backbone'
BOARD = ROOT/'outputs/timesfm_test_second_with_backbone_experience_notes_20261220/board'
TRAJECTORY = ROOT/'outputs/eia930_continuous_v3_20261204/h24/timesfm25'
TRIGGER = ROOT/'outputs/fase_eia_timesfm25_fixed_q85_20261207'


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix='.tmp-', dir=path.parent)
    try:
        with os.fdopen(fd, 'w') as f:
            json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
            f.write('\n'); f.flush(); os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp): os.unlink(tmp)


def read_prediction(path, now):
    with np.load(path, allow_pickle=False) as z:
        if z['issue_time'].astype('datetime64[ns]') != np.datetime64(now, 'ns'):
            raise ValueError(f'prediction timestamp mismatch: {path}')
        arr = np.asarray(z['point'])[:, :, 0].T
    if arr.shape != (24, 44) or not np.isfinite(arr).all():
        raise ValueError(f'invalid forecast: {path}')
    return arr


class Predictor:
    def __init__(self, out, ledger):
        self.out = out
        panel = load_panel()
        self.times, self.causal, self.observed, self.channels = panel.times, panel.causal, panel.observed, panel.channels
        self.provider = FullBaselineHistory(ledger, self.channels, context_times=self.times,
                                            context_values=self.causal, max_history_days=365)
        self.active = {}

    def forecast(self, event, day, seed_replay=None):
        if event['selected'] == 'raw':
            raise ValueError('raw should be handled using the baseline record')
        event_id = event['trigger']
        dest = self.out/'predictions'/f'{day}.npz'
        if dest.exists(): return read_prediction(dest, day)
        if seed_replay:
            cached = seed_replay/'predictions'/f'{day}.npz'
            if cached.exists():
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(cached, dest)
                return read_prediction(dest, day)
        if event_id not in self.active:
            root = Path(event['program'])
            files = {str(p.relative_to(root)):p.read_text() for p in root.rglob('*.py') if '__pycache__' not in p.parts}
            code = files.pop('candidate.py')
            bank = ProgramBank(); bank.add('candidate', code, files=files)
            work = self.out/'versions'/event_id
            work.mkdir(parents=True, exist_ok=True)
            scope = json.dumps({'branch':str(self.out.resolve()), 'event':event_id, 'history_days':365}, sort_keys=True)
            # Existing second-trigger replay can supply its final online state when
            # the cached 56-day run has been exhausted without a new trigger.
            if seed_replay and not (work/'state/online_state.json').exists():
                old_state = seed_replay/'state/online_state.json'
                cached_days = sorted((seed_replay/'predictions').glob('*.npz'))
                if old_state.exists() and cached_days and str(np.datetime64(day)-np.timedelta64(1,'D'))[:10] == cached_days[-1].stem:
                    (work/'state').mkdir(exist_ok=True)
                    shutil.copy2(old_state, work/'state/online_state.json')
                    scope = json.loads(old_state.read_text())['scope']
            existing = work/'state/online_state.json'
            if existing.exists(): scope = json.loads(existing.read_text())['scope']
            tools = make_tools(checkpoint_for('timesfm25'), work/'native')
            self.active[event_id] = (PersistentPipelineRunner(work/'state', bank, 'candidate', tools,
                                                              self.provider, scope=scope), tools)
        runner, _ = self.active[event_id]
        origin = np.datetime64(day, 'ns')
        j = int(np.searchsorted(self.times, origin))
        if self.times[j] != origin or j < 72 or j+24 > len(self.times): raise ValueError('missing panel origin')
        items = [{'id':name, 'y':self.causal[j-72:j,k][None,:], 'timestamps':self.times[j-72:j+24],
                  'observed':np.isfinite(self.observed[j-72:j,k])[None,:], 'known':{}, 'past':{},
                  'known_raw':{}, 'past_raw':{}, 'static':{}} for k,name in enumerate(self.channels)]
        forecast = runner.step(View(items,24,24,['target'],'h'))
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_name(dest.name+'.tmp.npz')
        np.savez_compressed(tmp, point=forecast.point, quantiles=forecast.quantiles, issue_time=origin)
        tmp.replace(dest)
        return read_prediction(dest, origin)

    def close(self):
        for _, tools in self.active.values():
            if tools.backend is not None and hasattr(tools.backend.forecaster, 'close'):
                tools.backend.forecaster.close()


def research_event(out, group, day, board, kev_gpu):
    manifest = out/'events'/f'{day}.json'
    if manifest.exists(): return json.loads(manifest.read_text())
    research = out/'research'/day
    if not (research/'finished.json').exists():
        if research.exists():
            raise RuntimeError(f'incomplete prior research requires inspection: {research}')
        cmd = [sys.executable, '-u', '-m', 'openmle_tta.run_timersi_eia_point_phase1',
               '--output-dir',str(research),'--cutoff',day,'--backbone','timesfm25','--iterations','6',
               '--native-cache-source',str(ROOT/'outputs/timersi_eia_timesfm_first_prompt_online_3probe_tmux_20261216_retry/research/native-cache')]
        if group == 'with':
            cmd += ['--experience-board',str(board),'--experience-simulated-history',
                    '--kev-python',str(ROOT/'.kev-worker-gpu-venv/bin/python'),
                    '--kev-device','cuda','--kev-cuda-visible-devices',kev_gpu]
        else:
            cmd += ['--disable-experience-retrieval']
        (out/'logs').mkdir(exist_ok=True)
        print('research start', group, day, flush=True)
        with (out/'logs'/f'{day}.log').open('a') as log:
            subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True, cwd=ROOT)
    result = json.loads((research/'finished.json').read_text())
    selected = result['selected']
    program = None if selected == 'raw' else str((research/'research/iterations'/('e000-iter-'+selected.rsplit('_',1)[1])/'code').resolve())
    publication = str(np.datetime64(day,'D')+np.timedelta64(1,'D'))
    event = {'trigger':day, 'publication':publication, 'selected':selected, 'program':program,
             'research':str(research.resolve()), 'summary':'pending 28-day maturity' if group == 'with' else 'disabled'}
    atomic_json(manifest, event)
    print('published',group,day,selected,flush=True)
    return event


def current_board(out):
    """Use the most recently published 28-day card's independently copied board."""
    base = out/'board/experience_board.jsonl'
    for marker in sorted((out/'cards').glob('*/card.json')):
        data = json.loads(marker.read_text())
        path = Path(data['board'])
        if not path.is_file(): raise ValueError(f'missing experience board: {path}')
        base = path
    return base


def mature_cards(out, day):
    """Summarize the actual 28 deployment forecasts only after all labels mature."""
    from .score_timersi_online_replay import score_replay
    from timersi_u1.core import RAW
    now = np.datetime64(day, 'D')
    for event_file in sorted((out/'events').glob('*.json')):
        event = json.loads(event_file.read_text())
        if event.get('summary') != 'pending 28-day maturity': continue
        start = np.datetime64(event['publication'], 'D')
        maturity = start + np.timedelta64(28,'D')
        if maturity >= now: continue
        last_origin = start + np.timedelta64(27,'D')
        later = [p.stem for p in (out/'events').glob('*.json')
                 if event['trigger'] < p.stem and np.datetime64(p.stem,'D') < last_origin]
        if later:
            raise ValueError(f'published version changed during its 28-day evidence window: {later}')
        card_out = out/'cards'/event['trigger']
        if (card_out/'card.json').exists(): continue
        score_dir = out/'evidence'/event['trigger']
        predictions = score_dir/'predictions'; predictions.mkdir(parents=True, exist_ok=True)
        for i in range(28):
            date = str(start+np.timedelta64(i,'D'))
            src = out/'predictions'/f'{date}.npz'
            if not src.is_file(): raise ValueError(f'missing published prediction {src}')
            dest = predictions/src.name
            if not dest.exists(): os.link(src,dest)
        if event['selected'] == 'raw':
            program = score_dir/'raw-program'; program.mkdir(exist_ok=True)
            (program/'candidate.py').write_text(RAW)
        else:
            program = Path(event['program'])
        score_replay(score_dir, program, 'timesfm25', start, [28], fit_history_days=365)
        cmd = [sys.executable,'-u','-m','openmle_tta.publish_test_experience',
               '--research',event['research'],'--report',str(score_dir/'report.json'),
               '--base-board',str(current_board(out)),'--output-dir',str(card_out),'--before',day]
        print('generating matured card',event['trigger'],'at',day,flush=True)
        subprocess.run(cmd, cwd=ROOT, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--group',choices=SEEDS,required=True)
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--kev-gpu',default='2')
    parser.add_argument('--end',help='Optional exclusive cutoff for a bounded replay')
    parser.add_argument('--stop-before-search',action='store_true',help='Validation: stop at first new request')
    args = parser.parse_args()
    os.environ.update(TIMERSI_EIA_72='1', TIMERSI_EIA_BACKBONE='timesfm25',
        TIMERSI_EIA_RUNTIME=str(Path(sys.prefix).resolve()), TIMERSI_TIMESFM_DEVICE='cpu', TIMERSI_EIA_API_NETWORK='1')
    torch.set_num_threads(2)
    out = args.output_dir.resolve(); out.mkdir(parents=True, exist_ok=True)
    os.environ['TIMERSI_E185_ROOT'] = str(out)
    import fcntl
    lock = (out/'RUN.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    seed = SEEDS[args.group]; second = seed['second']
    board = out/'board/experience_board.jsonl'
    if args.group == 'with' and not board.exists(): shutil.copytree(BOARD,out/'board')
    second_research = Path(str(SECOND_RESEARCH).format(group=args.group))
    second_replay = Path(str(SECOND_REPLAY).format(group=args.group))
    seed_event = {'trigger':second,'publication':str(np.datetime64(second)+np.timedelta64(1,'D')),
                  'selected':'e000_candidate_'+seed['iteration'],
                  'program':str(second_research/'research/iterations'/('e000-iter-'+seed['iteration'])/'code'),
                  'research':str(second_research),'summary':'existing 28-day card' if args.group=='with' else 'disabled'}
    event_file = out/'events'/f'{second}.json'
    if not event_file.exists(): atomic_json(event_file, seed_event)
    rows_file = out/'rows.json'
    saved = json.loads(rows_file.read_text()) if rows_file.exists() else []
    policy = EIAFixedTrigger.load(TRIGGER/'pretest_trigger.pt')
    scheduler_state = json.loads((TRIGGER/'pretest_scheduler.json').read_text())
    scheduler = EIARequestCooldown.from_state(scheduler_state)
    ledger, _, _, _, _ = load_inputs('timesfm25')
    lookup = {str(int(t.astype('int64'))):i for i,t in enumerate(ledger.issue_times)}
    pending = deque()
    for eid,item in sorted(policy.runtime.pending.items(),key=lambda x:x[1]['target_end']):
        i = lookup[eid]
        pending.append((int(item['target_end']),eid,np.where(ledger.valid_mask[i],ledger.targets[i],np.nan).T))
    if set(scheduler_state['pending_event_ids']) != {eid for _,eid,_ in pending}:
        raise ValueError('trigger pending state mismatch')
    prior = {r['date']:r for r in json.loads((TRIGGER/'rows.json').read_text())}
    predictor = Predictor(out, ledger)
    rows = []
    first_seen = second_seen = False
    try:
        for rec in test_records(TRAJECTORY):
            now=rec.cutoff_ns; day=str(np.datetime64(now,'ns'))[:10]
            if args.end and day >= args.end: break
            while pending and pending[0][0] < now:
                available,eid,target=pending.popleft()
                policy.observe(event_id=eid,target=target,available_at_ns=available,now_ns=now)
            if day <= FIRST:
                pred=rec.forecast;version='timesfm25_frozen'
            elif day <= second:
                path=Path(str(PRIOR).format(group=args.group))/(day+'.npz')
                pred=read_prediction(path,now);version='published_candidate'
            else:
                eligible=sorted(p for p in (out/'events').glob('*.json') if p.stem < day)
                if not eligible: raise ValueError('missing previously published version')
                event=json.loads(eligible[-1].read_text())
                version='published_'+event['trigger']+'_'+event['selected']
                if event['selected']=='raw':
                    pred=rec.forecast
                    dest=out/'predictions'/f'{day}.npz'; dest.parent.mkdir(parents=True,exist_ok=True)
                    if not dest.exists(): np.savez_compressed(dest,point=pred.T[:,:,None],issue_time=np.datetime64(day,'ns'))
                else:
                    pred=predictor.forecast(event,day,second_replay if event['trigger']==second else None)
            eid=str(now)
            d=policy.issue(event_id=eid,version=version,cutoff_ns=now,history_end_ns=rec.history_end_ns,
                           history=rec.history,pre_adapt_forecast=pred,target_end_ns=rec.target_end_ns)
            request,reason=scheduler.decide(now,d['trigger'])
            if day <= FIRST:
                old=prior[day]
                if request!=old['request'] or d['trigger']!=old['candidate']:
                    raise ValueError('prepublication trigger differs on '+day)
            if day == FIRST: first_seen=request
            if day == second: second_seen=request
            row={'date':day,'version':version,'status':d['status'],'risk':d['risk_score'],
                 'threshold':d['threshold'],'high':d['single_window_trigger'],'high_count':d['high_count'],
                 'candidate':d['trigger'],'request':request,'reason':reason,'revision':d['model_revision']}
            if len(rows)<len(saved):
                old=saved[len(rows)]
                if any(old[k]!=row[k] for k in ('date','version','candidate','request','revision')):
                    raise ValueError('resume trigger mismatch at '+day)
            rows.append(row)
            pending.append((rec.target_end_ns,eid,rec.target))
            if len(rows)>len(saved): atomic_json(rows_file,rows)
            if args.group == 'with' and day > second:
                mature_cards(out, day)
            if request and day>FIRST:
                print('trigger',args.group,day,'risk',d['risk_score'],flush=True)
                if day < second: raise ValueError('unexpected trigger before known second trigger')
                if day > second:
                    if args.stop_before_search:
                        print('validation stopped before search',day,flush=True); return
                    research_event(out,args.group,day,current_board(out) if args.group == 'with' else board,args.kev_gpu)
        if not first_seen or (not args.end or args.end>second) and not second_seen:
            raise ValueError('known first/second request was not reproduced')
        atomic_json(out/'complete.json',{'status':'complete','group':args.group,'last_date':rows[-1]['date'],
                    'requests':[x['date'] for x in rows if x['request']],'scope':'retrospective closed loop; no 28/56-day evaluation'})
        print('complete', args.group, rows[-1]['date'], flush=True)
    finally:
        predictor.close()


if __name__ == '__main__': main()
