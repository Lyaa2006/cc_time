"""Trigger -> mature historical horizons -> Evo -> local active adapter.

This module consumes precomputed Trigger decisions and frozen forecast ledgers;
it does not infer trigger decisions or send forecasts to an external service.
"""
from __future__ import annotations

import fcntl
import json
import math
import os
import threading
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from openmle_tta import evo_adapter as base
from openmle_tta.online_ledger import timestamp
from openmle_tta.online_protocols import load_protocol
from openmle_tta.online_registry import Registry, atomic_bytes
from openmle_tta.online_sandbox import execute
from openmle_tta.search_objective import SearchObjective


@contextmanager
def registry_lock(registry):
    with (registry.root/'run.lock').open('a+') as handle:
        fcntl.flock(handle,fcntl.LOCK_EX)
        try:yield
        finally:fcntl.flock(handle,fcntl.LOCK_UN)


def utc_now():return datetime.now(timezone.utc).isoformat()



def metric_feedback_text(metrics, incumbent_metrics, per_window, objective, execution_output=''):
    """Keep complete aggregate metrics visible under Evo's first/last 2500-char trim.

    The full per-window payload remains in AUX_EVAL_INFO; very long per-window
    detail may be trimmed by the upstream LLM prompt renderer.
    """
    def block(label, payload):
        text=label+json.dumps(payload,ensure_ascii=True,separators=(',',':'),allow_nan=False,default=str)+'\n'
        if len(text)>2300:
            raise ValueError(label+' aggregate metric payload exceeds safe LLM prompt budget')
        return text
    first=block('Candidate aggregate metrics: ', {'objective':objective.as_dict(),'metrics':metrics})
    last=block('Incumbent aggregate metrics: ',incumbent_metrics)
    detail=json.dumps(per_window,ensure_ascii=True,separators=(',',':'),allow_nan=False,default=str)
    return first+'Historical per-window metrics: '+detail+'\nCandidate execution output: '+execution_output+'\n'+last

def seed_solver(solver,api,code,scores,objective=None, *, plan='Frozen base forecast'):
    """Put the frozen base forecast into Evo's actual initial journal."""
    from dojo.core.solvers.utils.metric import MetricValue
    objective=objective or SearchObjective()
    solver.create_root_node()
    feedback={'metrics':scores['metrics'],'per_window':scores['per_window']}
    node=api['Node'](code=code,plan=plan,analysis='Replayed on mature historical horizons.',
        metric=MetricValue(objective.value(scores['metrics']),maximize=objective.maximize,info=feedback),is_buggy=False,
        parents=[solver.root_node],operators_used=['seed'])
    node.absorb_exec_result(api['ExecutionResult'](term_out=[metric_feedback_text(scores['metrics'],scores['metrics'],scores['per_window'],objective)],
        exec_time=0,exit_code=0,timed_out=False))
    solver._append_evaluated_node(node)


class HistoricalTask(base.CausalChronosTask):
    """Score each historical horizon separately with its own causal training data."""
    def __init__(self, api, out, ledger, cases, protocol, deadline, objective=None):
        self.api,self.out,self.ledger,self.cases,self.protocol,self.deadline=api,out,ledger,cases,protocol,deadline
        self.data_dir=out/'sandbox_data';self.data_dir.mkdir(parents=True,exist_ok=True)
        self.counter=0;self.stop_requested=False;self.lock=threading.Lock()
        self.baseline_scores=None
        self.objective=objective or SearchObjective()

    def _sandbox(self,code,*,base,history,full_history,tag):
        self.counter+=1
        result=execute(code,out=self.out,data_dir=self.data_dir,counter=self.counter,deadline=self.deadline,
                       base=base,history=history,full_history=full_history,tag=tag)
        if result[-1] and time.monotonic()>=self.deadline:self.stop_requested=True
        return result

    def prepare(self, **kwargs):
        desc=(f'Adapt frozen {self.ledger.dataset_id} forecasts. The dataset metric protocol is '
              f'{self.ledger.protocol}; forecasts have {self.ledger.horizon} future steps at '
              f'{self.ledger.frequency_seconds}-second cadence. '
              'Return one Python code block defining adapt(train_base, train_target, eval_base, train_history, eval_history). '
              'Arrays have shape [origins, ..., horizon]. Each call evaluates exactly one forecast origin. '
              'Training consists exclusively of fully revealed forecast windows available before that origin; '
              'missing targets are NaN. History arguments are empty. Return finite predictions matching eval_base shape. '
              'The evaluator reports all available aggregate metrics plus per-window details on historical revealed horizons; '
              'These scores are reused for search and are not independent confirmation. '
              f'Candidate code cannot access evaluation labels or network. {self.objective.direction.capitalize()} the aggregate metric named {self.objective.metric}. '
              'Do not rely on forecast inputs from other evaluation origins.')
        return {'solver_interpreter':None},{self.api['TASK_DESCRIPTION']:desc,'lower_is_better':not self.objective.maximize,
            'data_description':'','public_system_prompt':'','public_user_prompt':''}

    def evaluate(self,code):
        preds=[];targets=[];masks=[];per=[];outputs=[];total_seconds=0.0
        with self.lock:
            for case in self.cases:
                tr,ty=self.ledger.training(case.train_indices)
                np.savez_compressed(self.data_dir/'train.npz',base=tr,target=ty,history=np.empty((0,),np.float32))
                ev=self.ledger.predictions[case.index:case.index+1]
                pred,msg,elapsed,exit_code,timed=self._sandbox(code,base=ev,history=np.empty((0,),np.float32),
                    full_history=np.empty((0,),np.float32),tag='historical')
                total_seconds+=elapsed;outputs.append(msg[-1000:])
                if pred is None:
                    return None,{'error':'candidate execution failed','exit_code':exit_code,'timed_out':timed,
                                 'output':msg[-2000:],'elapsed':total_seconds}
                target=self.ledger.targets[case.index:case.index+1]
                mask=self.ledger.valid_mask[case.index:case.index+1]
                per.append({'issue_time':str(self.ledger.issue_times[case.index]),
                            'metrics':self.protocol.score(pred,target,mask)})
                preds.append(pred);targets.append(target);masks.append(mask)
        score=self.protocol.score(np.concatenate(preds),np.concatenate(targets),np.concatenate(masks))
        self.objective.value(score)
        return {'metrics':score,'per_window':per},{'elapsed':total_seconds,'output':'\n'.join(outputs)}

    def step_task(self,state,action):
        scores,execution=self.evaluate(action)
        if scores is None:
            result=self.api['ExecutionResult'](term_out=[execution['output']],exec_time=execution['elapsed'],
                exit_code=execution['exit_code'] if execution['exit_code'] is not None else 1,
                timed_out=execution['timed_out'])
            return state,{self.api['EXECUTION_OUTPUT']:result,self.api['VALIDATION_FITNESS']:None,
                          self.api['AUX_EVAL_INFO']:execution,'valid_solution':False}
        feedback={'metrics':scores['metrics'],'per_window':scores['per_window'],
                  'incumbent_metrics':None if self.baseline_scores is None else self.baseline_scores['metrics']}
        output=metric_feedback_text(scores['metrics'],feedback['incumbent_metrics'],scores['per_window'],self.objective,execution['output'])
        return state,{self.api['EXECUTION_OUTPUT']:self.api['ExecutionResult'](term_out=[output],
            exec_time=execution['elapsed'],exit_code=0,timed_out=False),
            self.api['VALIDATION_FITNESS']:self.objective.value(scores['metrics']),
            self.api['AUX_EVAL_INFO']:feedback,'valid_solution':True}


def handle_trigger(ledger,event,registry_dir,*,max_seconds=1200,feedback_windows=7,
                   history_windows=56,min_history=1,min_relative_gain=0.0,non_overlapping=True,
                   objective_metric="mae",objective_direction="minimize",pipeline_contexts=None,
                   pipeline_checkpoint=None):
    """Process an external trigger, publish a passing candidate, then return.

    Publication means updating a scoped local registry. A forecast service must
    call apply_active to consume it. Selection uses adaptive historical fitness.
    """
    objective=SearchObjective(objective_metric,objective_direction)
    if not isinstance(event.get('trigger'),bool):raise ValueError('event.trigger must be boolean')
    if not event['trigger']:return {'status':'waiting','reason':'trigger is false'}
    if not str(event.get('event_id','')).strip():raise ValueError('event_id is required')
    cutoff=timestamp(event['cutoff_time'])
    if cutoff>timestamp(datetime.now(timezone.utc).replace(tzinfo=None)):
        raise ValueError('trigger cutoff must not be in the future')
    if max_seconds<5 or feedback_windows<1 or not 0<=min_relative_gain<1:
        raise ValueError('invalid search budget or relative gain threshold')
    if not os.environ.get('DEEPSEEK_API_KEY'):
        raise RuntimeError('DEEPSEEK_API_KEY is required for OpenMLE search')
    if (pipeline_contexts is None) != (pipeline_checkpoint is None):
        raise ValueError('pipeline search requires both ledger contexts and a checkpoint')
    if ledger.protocol=='eia930' and any(k in ledger.protocol_options for k in ('train_std','seasonal_scale')):
        available=ledger.protocol_options.get('scales_available_at')
        if available is None or timestamp(available)>cutoff:
            raise ValueError('EIA metric scales must have been available by the trigger cutoff')
    registry=Registry(registry_dir,ledger)
    import hashlib
    event_key=hashlib.sha256(str(event['event_id']).encode()).hexdigest()[:24]
    with registry_lock(registry):
        done=registry.root/'events'/event_key/'result.json'
        if done.exists():
            result=json.loads(done.read_text())
            if result['event']['cutoff_time']!=str(event['cutoff_time']):raise ValueError('event_id reused with different cutoff')
            if result.get('objective',SearchObjective().as_dict())!=objective.as_dict():raise ValueError('event_id reused with different objective')
            if result.get('pipeline',False)!=(pipeline_contexts is not None):raise ValueError('event_id reused with different interface')
            return result
        active=registry.active()
        if active and cutoff<=timestamp(active[0]['trigger_cutoff']):
            raise ValueError('trigger must be newer than the active adapter trigger')
        if pipeline_contexts is not None:
            if feedback_windows != 7 or ledger.horizon * ledger.frequency_seconds != 86400:
                raise ValueError('pipeline mode requires seven 24-hour feedback windows')
            history_windows=56
        cases=ledger.cases(cutoff,feedback_windows=feedback_windows,history_windows=history_windows,
                           min_history=min_history,non_overlapping=non_overlapping)
        if pipeline_contexts is not None:
            import numpy as np
            if not np.all(np.diff(ledger.issue_times[[c.index for c in cases]]) == np.timedelta64(1,'D')):
                raise ValueError('pipeline feedback must cover seven consecutive daily origins')
        out=done.parent;out.mkdir(parents=True,exist_ok=True)
        protocol=load_protocol(ledger.protocol,ledger.protocol_options)
        os.environ.setdefault('LOGGING_DIR',str(out/'logs'))
        api=base.imports_from_clean_source();api['config_logger'](None)
        deadline=time.monotonic()+max_seconds
        if pipeline_contexts is not None:
            from .online_pipeline import PipelineTask, PIPELINE_BASELINE
            if pipeline_checkpoint is None:raise ValueError('pipeline_checkpoint is required for pipeline search')
            task=PipelineTask(api,out,ledger,cases,protocol,deadline,objective,pipeline_contexts,pipeline_checkpoint)
            baseline_code=PIPELINE_BASELINE
        else:
            task=HistoricalTask(api,out,ledger,cases,protocol,deadline,objective)
            baseline_code=base.BASELINE_CODE
        baseline,detail=task.evaluate(baseline_code)
        if baseline is None:raise RuntimeError('base forecast failed evaluation: '+detail['output'])
        incumbent=baseline
        if active and bool(active[0].get('pipeline',False)) != (pipeline_contexts is not None):
            raise ValueError('active artifact interface differs from requested search mode')
        if active:
            incumbent,detail=task.evaluate(active[1])
        if incumbent is None:raise RuntimeError('current adapter failed evaluation: '+detail['output'])
        task.baseline_scores=incumbent
        remaining=int(deadline-time.monotonic())
        if remaining<5:raise TimeoutError('search budget exhausted evaluating incumbent')
        state,info=task.prepare()
        if pipeline_contexts is None:
            info[api['TASK_DESCRIPTION']]+='\nStart each search from frozen base forecasts; do not build on previous adapter code.'
        solver,_=base.make_solver(api,info,out,max_seconds=remaining,metric_label=objective.metric,maximize=objective.maximize)
        seed_solver(solver,api,baseline_code,baseline,objective)
        print(json.dumps({'event':'native_evo_tree_search_started','event_id':event['event_id'],
            'scope':registry.scope,'feedback_origins':[str(ledger.issue_times[c.index]) for c in cases]}),flush=True)
        error=None;best_code=None;best_node=None
        try:
            if pipeline_contexts is not None:
                from .evo_pipeline_workspace import pipeline_workspace_tools
                with pipeline_workspace_tools(task,out,active[1] if active else baseline_code,solver=solver):
                    _,best_code,best_node=solver(task,state)
            else:
                _,best_code,best_node=solver(task,state)
        except Exception as exc:error=type(exc).__name__+': '+str(exc)
        # The solver may exit on an API error after useful checkpoints exist.
        checkpoint=out/'checkpoint/journal.jsonl'
        rows=[]
        if checkpoint.exists():
            for line in checkpoint.read_text().splitlines():
                try:rows.append(json.loads(line))
                except json.JSONDecodeError:continue
        valid=[r for r in rows if isinstance(r.get('metric'),(int,float)) and not r.get('is_buggy') and math.isfinite(r['metric'])]
        best=(max if objective.maximize else min)(valid,key=lambda r:r['metric']) if valid else None
        base_mae=objective.value(incumbent['metrics']);best_mae=float(best['metric']) if best else None
        gain=objective.improvement(base_mae,best_mae) if best is not None else None
        eligible=best is not None and gain>0 and gain>=min_relative_gain
        external_evidence_unverified=bool(getattr(task,'external_search_used',False))
        record=None
        if eligible:
            record=registry.publish(best['code'],{'event_id':str(event['event_id']), 'trigger_cutoff':str(cutoff),
                'published_at':utc_now(),'objective':objective.as_dict(),'metric':objective.metric,'incumbent_metric':base_mae,'candidate_metric':best_mae,
                'incumbent_mae':base_mae if objective.metric=='mae' else None,
                'candidate_mae':best_mae if objective.metric=='mae' else None,
                'relative_gain':gain,'pipeline':pipeline_contexts is not None,'evidence':'adaptive historical feedback; not independent validation'})
        result={'status':'published' if eligible else 'unchanged','event':event,'scope':registry.scope,'objective':objective.as_dict(),
            'pipeline':pipeline_contexts is not None,
            'feedback_origins':[str(ledger.issue_times[c.index]) for c in cases],
            'feedback_available_at':[str(ledger.label_available_at[c.index]) for c in cases],
            'base_baseline':baseline,'incumbent':incumbent,'candidate_metrics':None if best is None else best.get('metric_info'),
            'candidate_metric':best_mae,'candidate_mae':best_mae if objective.metric=='mae' else None,'relative_gain':gain,'min_relative_gain':min_relative_gain,
            'search_error':error,'nodes':len(rows),'valid_nodes':len(valid),'active':record,
            'external_search_used':external_evidence_unverified,
            'evidence':'Seven revealed historical horizons repeatedly used for search; adaptive, not an independent test.'}
        atomic_bytes(done,json.dumps(result,indent=2,default=str).encode())
        return result


def apply_active(ledger,registry_dir,issue_time,forecast,*,history_windows=56,min_history=1,timeout=600):
    """Apply published adapter to one current issued forecast in the sandbox."""
    registry=Registry(registry_dir,ledger)
    # Atomic pointer replacement allows inference to continue while a search
    # holds the writer lock; it sees either the old or the new complete record.
    active=registry.active()
    ev=np.asarray(forecast)
    if ev.shape != (1,*ledger.predictions.shape[1:]) or not np.isfinite(ev).all():
        raise ValueError('forecast must be finite and shaped [1,...,horizon] for this scope')
    if active is None:return ev.copy(),{'status':'baseline'}
    if active[0].get('pipeline',False):raise ValueError('active artifact is a pipeline; use apply_pipeline')
    if timestamp(issue_time)<timestamp(active[0]['published_at'].replace('+00:00','')):
        raise ValueError('active adapter was not yet published at this forecast issue time')
    indices=ledger.train_indices(issue_time,history_windows,min_history)
    import tempfile
    with tempfile.TemporaryDirectory(prefix='apply-',dir=registry.root) as tmp:
        task=object.__new__(HistoricalTask)
        task.out=Path(tmp);task.data_dir=task.out/'sandbox_data';task.data_dir.mkdir()
        task.deadline=time.monotonic()+timeout;task.counter=0;task.stop_requested=False
        tr,ty=ledger.training(indices)
        np.savez_compressed(task.data_dir/'train.npz',base=tr,target=ty,history=np.empty((0,),np.float32))
        pred,msg,elapsed,exit_code,timed=task._sandbox(active[1],base=ev,history=np.empty((0,),np.float32),
            full_history=np.empty((0,),np.float32),tag='apply')
        if pred is None:raise RuntimeError(f'active adapter failed: {msg[-1000:]}')
    return pred,{'status':'adapted','sha256':active[0]['sha256'],'published_at':active[0]['published_at']}
