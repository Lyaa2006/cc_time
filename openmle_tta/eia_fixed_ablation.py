"""EIA h24 fixed-schedule ablation. Default action is read-only preflight.

Actual search requires --execute and a new output directory. See
 docs/EIA_FIXED_ABLATION.md before running.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
import numpy as np
from .evaluate_eia_original import original_metrics
from .online_ledger import ForecastLedger, Case
from .online_tta import HistoricalTask, seed_solver
from .search_objective import SearchObjective
from . import evo_adapter as evo

ROOT=Path(__file__).resolve().parents[1]
SOURCE=Path('/mnt/lyaa/time_series')
PANEL=SOURCE/'data/derived/energybench_eia930_load_v1/panel.npz'
HISTORY=SOURCE/'outputs/eia930_load_chronos2_train_rollout_cache_v1/chronos2.npz'
TEST=ROOT/'outputs/eia930_continuous_v3_20261204/h24/chronos2'
DAYS=(48,96,144,192,240,288)
START=np.datetime64('2025-10-01T00','ns')


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


from .interfaces.test_ledger import load_inputs


def selection(ledger,cutoff):
    eligible=ledger.mature_indices(cutoff)
    if len(eligible)<64:raise ValueError('insufficient history')
    selected=eligible[-64:]; train=selected[:56]; feedback=selected[57:]
    expected=cutoff-np.arange(65,1,-1)*np.timedelta64(1,'D')
    if not np.array_equal(ledger.issue_times[selected],expected):raise ValueError('history or feedback not contiguous and strictly mature')
    if not np.all(ledger.label_available_at[train] < ledger.issue_times[feedback[0]]):raise ValueError('training not mature before first feedback origin')
    if not all(ledger.valid_mask[i].any() for i in selected):raise ValueError('empty target window')
    return train,feedback


def deployment_training_indices(ledger, origin):
    """Latest 56 daily Chronos windows fully available strictly before issue."""
    indices=ledger.train_indices(origin,56,56)
    expected=origin-np.arange(57,1,-1)*np.timedelta64(1,'D')
    if not np.array_equal(ledger.issue_times[indices],expected):
        raise ValueError('deployment training windows must be consecutive and strictly mature')
    if not np.all(ledger.label_available_at[indices]<origin):
        raise ValueError('deployment training includes unavailable feedback')
    return indices


class EIAScore:
    def __init__(self,std,seasonal):self.std,self.seasonal=std,seasonal
    def score(self,p,y,m):
        r=original_metrics(p,y,m,self.std,self.seasonal)
        return {'mae':r['test_mae_raw'],'mse':r['test_mse_raw'],'rmse':float(np.sqrt(r['test_mse_raw'])),**r}


def worker(directory):
    """Internal process; external parent enforces a hard wall-clock deadline."""
    out=Path(directory); config=json.loads((out/'request.json').read_text())
    ledger,_,_,std,seasonal=load_inputs(); cutoff=np.datetime64(config['cutoff'],'ns')
    tr,ev=selection(ledger,cutoff)
    objective=SearchObjective(config.get('objective_metric','test_mae_raw'),config.get('objective_direction','minimize'))
    objective.value(EIAScore(std,seasonal).score(ledger.predictions[ev],ledger.targets[ev],ledger.valid_mask[ev]))
    evo.load_dotenv(SOURCE/'.env')
    if not os.environ.get('DEEPSEEK_API_KEY'):raise RuntimeError('DEEPSEEK_API_KEY missing')
    os.environ['LOGGING_DIR']=str(out/'logs')
    api=evo.imports_from_clean_source();api['config_logger'](None)
    cases=[Case(int(i),tr) for i in ev]
    task=HistoricalTask(api,out,ledger,cases,EIAScore(std,seasonal),time.monotonic()+1150,objective)
    original_prepare=task.prepare
    def prepare(**kwargs):
        state,info=original_prepare(**kwargs)
        info[api['TASK_DESCRIPTION']]+=(' All seven evaluation origins share the same fixed 56-day training set, strictly before the feedback period. '
            'Start from the Chronos-2 identity forecast; no prior adapter, trigger, experience board, or external memory. '
            f'{objective.direction.capitalize()} {objective.metric}; report raw MSE, normalized MAE/MSE and daily-naive MASE as additional metrics.')
        return state,info
    task.prepare=prepare
    baseline,detail=task.evaluate(evo.BASELINE_CODE)
    if baseline is None:raise RuntimeError('baseline failed: '+str(detail))
    task.baseline_scores=baseline
    state,info=task.prepare();solver,_=evo.make_solver(api,info,out,max_seconds=1100,metric_label=objective.metric,maximize=objective.maximize)
    seed_solver(solver,api,evo.BASELINE_CODE,baseline,objective)
    (out/'baseline.json').write_text(json.dumps(baseline,indent=2))
    solver(task,state)


def run_search(out,cutoff,objective=None):
    objective=objective or SearchObjective("test_mae_raw")
    out.mkdir(parents=True,exist_ok=False)
    (out/'request.json').write_text(json.dumps({'cutoff':str(cutoff),'limit_seconds':1200,'objective_metric':objective.metric,'objective_direction':objective.direction},indent=2))
    started=time.monotonic()
    with (out/'worker.log').open('w') as log:
        proc=subprocess.Popen([sys.executable,'-m','openmle_tta.eia_fixed_ablation','--worker',str(out)],stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        try:rc=proc.wait(timeout=1200);timed=False
        except subprocess.TimeoutExpired:
            import signal
            os.killpg(proc.pid,signal.SIGKILL);proc.wait();rc=proc.returncode;timed=True
    rows=[]; journal=out/'checkpoint/journal.jsonl'
    if journal.exists():
        for line in journal.read_text().splitlines():
            try:rows.append(json.loads(line))
            except json.JSONDecodeError:continue
    valid=[r for r in rows if isinstance(r.get('metric'),(int,float)) and np.isfinite(r['metric']) and not r.get('is_buggy') and isinstance(r.get('code'),str)]
    result={'returncode':rc,'timed_out':timed,'elapsed_seconds':time.monotonic()-started,'nodes':len(rows),'valid_nodes':len(valid)}
    if not valid or not (out/'baseline.json').exists():raise RuntimeError('search failed; inspect '+str(out))
    # A worker exception is not treated as a completed search. A hard timeout can
    # recover an already evaluated checkpoint, but must be explicitly audited.
    if rc!=0 and not timed:raise RuntimeError('search worker failed; inspect '+str(out))
    best=(max if objective.maximize else min)(valid,key=lambda r:r['metric']); code=best['code']
    (out/'best_candidate.py').write_text(code)
    result.update({'objective':objective.as_dict(),'best_metric':best['metric'],'best_metrics':best.get('metric_info'),'sha256':hashlib.sha256(code.encode()).hexdigest()})
    (out/'result.json').write_text(json.dumps(result,indent=2,default=str))
    return code,result



def recover_search(out,cutoff,ledger,std,seasonal,objective=None):
    objective=objective or SearchObjective("test_mae_raw")
    """Recover a completed or interrupted search without another model call."""
    request=json.loads((out/'request.json').read_text())
    if np.datetime64(request['cutoff'],'ns') != cutoff:raise ValueError('recovery cutoff mismatch')
    saved=SearchObjective(request.get('objective_metric','test_mae_raw'),request.get('objective_direction','minimize'))
    if saved!=objective:raise ValueError('recovery objective mismatch')
    journal=out/'checkpoint/journal.jsonl'; rows=[]
    for line in journal.read_text().splitlines():
        try:rows.append(json.loads(line))
        except json.JSONDecodeError:continue
    valid=[r for r in rows if isinstance(r.get('metric'),(int,float)) and np.isfinite(r['metric']) and not r.get('is_buggy') and isinstance(r.get('code'),str) and r['code'].strip()]
    if not valid or not (out/'baseline.json').exists():raise RuntimeError('no recoverable scored search checkpoint: '+str(out))
    best=(max if objective.maximize else min)(valid,key=lambda r:r['metric']); code=best['code']
    tr,ev=selection(ledger,cutoff)
    import tempfile
    with tempfile.TemporaryDirectory(prefix='recheck-',dir=out) as tmp:
        task=HistoricalTask({},Path(tmp),ledger,[Case(int(i),tr) for i in ev],EIAScore(std,seasonal),time.monotonic()+600,objective)
        scored,detail=task.evaluate(code)
    if scored is None or not np.isclose(objective.value(scored['metrics']),best['metric'],rtol=1e-8,atol=1e-6):
        raise RuntimeError('recovered candidate did not reproduce checkpoint fitness: '+str(detail))
    digest=hashlib.sha256(code.encode()).hexdigest();result_file=out/'result.json'
    if result_file.exists():
        result=json.loads(result_file.read_text())
        if result['sha256']!=digest:raise ValueError('completed search checksum mismatch')
    else:
        # Exact termination time is unknown. Conservatively publish at the
        # 20-minute limit; this still precedes the next daily forecast.
        result={'returncode':None,'timed_out':False,'interrupted':True,'elapsed_seconds':1200,
                'elapsed_seconds_basis':'conservative upper bound; actual termination time unknown',
                'nodes':len(rows),'valid_nodes':len(valid),'best_metric':best['metric'],
                'best_metrics':best.get('metric_info'),'sha256':digest,
                'recovery':'reproduced checkpoint fitness locally; no additional search'}
    (out/'best_candidate.py').write_text(code)
    (out/'result.json').write_text(json.dumps(result,indent=2,default=str))
    return code,result

def invoke(code,ledger,train,index,out):
    from .online_sandbox import execute
    work=out/'apply';data=work/'data';data.mkdir(parents=True,exist_ok=True)
    x,y=ledger.training(train);np.savez_compressed(data/'train.npz',base=x,target=y,history=np.empty((0,),np.float32))
    p,msg,_,rc,timed=execute(code,out=work,data_dir=data,counter=index,deadline=time.monotonic()+600,
        base=ledger.predictions[index:index+1],history=np.empty((0,),np.float32),full_history=np.empty((0,),np.float32),tag='deployed')
    if p is None:raise RuntimeError(f'deployed candidate failed at {ledger.issue_times[index]}: {rc} {timed} {msg}')
    return p[0]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute',action='store_true');parser.add_argument('--resume',action='store_true');parser.add_argument('--check-runtime',action='store_true');parser.add_argument('--output-dir',type=Path)
    parser.add_argument('--test-days',type=int,default=335,help='number of consecutive test origins to replay; default full snapshot')
    parser.add_argument('--objective-metric',default='test_mae_raw')
    parser.add_argument('--objective-direction',choices=['minimize','maximize'],default='minimize')
    parser.add_argument('--worker',type=Path,help=argparse.SUPPRESS)
    args=parser.parse_args()
    if args.worker:worker(args.worker);return
    ledger,offset,meta,std,seasonal=load_inputs()
    objective=SearchObjective(args.objective_metric,args.objective_direction)
    if not max(DAYS)<args.test_days<=335:raise ValueError('test-days must include all six requests and not exceed 335')
    objective.value(EIAScore(std,seasonal).score(ledger.predictions[offset-2:offset-1],ledger.targets[offset-2:offset-1],ledger.valid_mask[offset-2:offset-1]))
    schedule=[]
    for day in DAYS:
        cutoff=START+np.timedelta64(day-1,'D');tr,ev=selection(ledger,cutoff)
        schedule.append({'day':day,'cutoff':str(cutoff),'train_first':str(ledger.issue_times[tr[0]]),'train_last':str(ledger.issue_times[tr[-1]]),'feedback_first':str(ledger.issue_times[ev[0]]),'feedback_last':str(ledger.issue_times[ev[-1]]),'latest_feedback_available':str(ledger.label_available_at[ev[-1]])})
    audit={'schedule':schedule,'training_days':56,'deployment_training':'rolling_56_strict_before_v1','feedback_days':7,'max_search_seconds':1200,'selection_metric':objective.metric,'objective':objective.as_dict(),'availability':'strict_before','search_seed':'Chronos-2 identity','board':False,'test_origins':args.test_days,'test_last_origin':str(ledger.issue_times[offset+args.test_days-1]),'test_end_exclusive':str(ledger.issue_times[offset+args.test_days-1]+np.timedelta64(1,'D')),'hashes':{str(p):sha(p) for p in [PANEL,HISTORY,TEST/'metadata.json',TEST/'predictions.npy',TEST/'targets.npy',TEST/'valid_mask.npy',TEST/'issue_times.npy',TEST/'label_available_at.npy']}}
    print(json.dumps(audit,indent=2),flush=True)
    if args.check_runtime or args.execute:
        import tempfile
        evo.load_dotenv(SOURCE/'.env')
        if not os.environ.get('DEEPSEEK_API_KEY'):raise RuntimeError('DEEPSEEK_API_KEY missing; runtime is not ready')
        with tempfile.TemporaryDirectory(prefix='eia-ablation-check-') as tmp:
            os.environ['LOGGING_DIR']=str(Path(tmp)/'logs')
            evo.imports_from_clean_source()
            tr,_=selection(ledger,START+np.timedelta64(47,'D'))
            checked=invoke(evo.BASELINE_CODE,ledger,tr,offset,Path(tmp))
            if not np.array_equal(checked,ledger.predictions[offset]):raise RuntimeError('sandbox identity check failed')
        print('Runtime preflight passed; no OpenMLE or API calls were made.',flush=True)
    if not args.execute:return
    if args.output_dir is None:raise ValueError('--output-dir is required with --execute')
    out=args.output_dir.resolve()
    if args.resume:
        if not out.is_dir():raise ValueError('resume directory does not exist')
        previous=json.loads((out/'preflight.json').read_text())
        if previous!=audit:raise ValueError('input or schedule changed since original run')
    else:
        out.mkdir(parents=True,exist_ok=False)
        (out/'preflight.json').write_text(json.dumps(audit,indent=2))
    deployed=np.empty_like(ledger.predictions[offset:offset+args.test_days]);versions=[];training_audit=[];active=None
    for j in range(args.test_days):
        idx=offset+j;origin=ledger.issue_times[idx]
        # Issue the day's forecast before the scheduled search.
        if active is None:
            deployed[j]=ledger.predictions[idx]
            training_audit.append(None)
        else:
            train=deployment_training_indices(ledger,origin)
            deployed[j]=invoke(active,ledger,train,idx,out)
            training_audit.append({'origin':str(origin),'train_first':str(ledger.issue_times[train[0]]),
                'train_last':str(ledger.issue_times[train[-1]]),
                'last_available_at':str(ledger.label_available_at[train[-1]]),'windows':len(train)})
        versions.append('chronos2' if active is None else hashlib.sha256(active.encode()).hexdigest())
        if j+1 in DAYS:
            search_dir=out/f'search_{j+1:03d}'
            if args.resume and search_dir.exists():
                code,result=recover_search(search_dir,origin,ledger,std,seasonal,objective)
            else:
                code,result=run_search(search_dir,origin,objective)
            # Since search takes at most 20 minutes, prospective publication is
            # after this issue and before the next 24-hour issue. No backdating.
            active=code
            result['simulated_publication_time']=str(origin+np.timedelta64(int(np.ceil(result['elapsed_seconds']*1e9)),'ns'))
            result['first_effective_origin']=str(origin+np.timedelta64(1,'D'))
            (out/f'search_{j+1:03d}'/'result.json').write_text(json.dumps(result,indent=2,default=str))
    np.save(out/'predictions.npy',deployed)
    for name in ('targets.npy','valid_mask.npy','issue_times.npy','label_available_at.npy'):
        np.save(out/name,np.load(TEST/name,allow_pickle=False)[:args.test_days])
    (out/'versions.json').write_text(json.dumps(versions,indent=2))
    (out/'deployment_training.json').write_text(json.dumps(training_audit,indent=2))
    meta.update({'origin_count':args.test_days,'last_origin':str(ledger.issue_times[offset+args.test_days-1]),
        'test_end_exclusive':str(ledger.issue_times[offset+args.test_days-1]+np.timedelta64(1,'D')), 'model_id':'chronos2_fixed_openmle_no_trigger_no_board','ablation':'fixed 48 days; rolling 56 deployment training; static 56 train and held-out 7 search feedback','search_objective':objective.as_dict(),'status':'complete'})
    (out/'metadata.json').write_text(json.dumps(meta,indent=2))
    metrics=original_metrics(deployed,ledger.targets[offset:offset+args.test_days],ledger.valid_mask[offset:offset+args.test_days],std,seasonal)
    (out/'metrics_original.json').write_text(json.dumps(metrics,indent=2))
    daily=[]
    for j,version in enumerate(versions):
        scores=original_metrics(deployed[j:j+1],ledger.targets[offset+j:offset+j+1],ledger.valid_mask[offset+j:offset+j+1],std,seasonal)
        daily.append({'origin':str(ledger.issue_times[offset+j]),'version':version,**scores})
    (out/'daily_metrics.json').write_text(json.dumps(daily,indent=2))

if __name__=='__main__':main()
