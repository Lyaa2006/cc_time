"""Train multi-probe research loop derived from EIA test research.

This path performs research only. It never opens selection or future labels and
never aliases point metrics to a different objective. Legacy FEV search stays
in the vendor package for tasks that explicitly use it.
"""
from pathlib import Path
import os
import shutil
import time
import numpy as np

from timersi_u1.core import write
from timersi_u1.data import EvaluationContext, historical_windows, make_view
from timersi_u1.research_design import context_comparison
from timersi_u1.research_packet import publish, publish_native_calls
from timersi_u1.search import export_program
from timersi_u1.timing import phase
from .timersi_eia_point_objective import aggregate, aggregate_channels, channel_errors, objective, point_errors


def recover_timed_out_session(session, session_dir, history, register_probe):
    """Evaluate an unsubmitted draft once after the agent has stopped on timeout."""
    import json
    session_dir = Path(session_dir)
    receipt_path = session_dir/'AGENT-RESULT.json'
    if not session.get('agent_error') or not receipt_path.is_file():
        return session
    receipt = json.loads(receipt_path.read_text())
    if receipt.get('timeout') is not True:
        return session
    completed = [entry for entry in history if entry.get('status') == 'complete']
    if completed:
        recovery = {'status':'retained_submitted_probe', 'reason':'agent timed out after submission'}
    elif session.get('probe_requests', 0) == 0:
        workspace = session_dir/'workspace'
        if not (workspace/'program/candidate.py').is_file():
            return session
        feedback = register_probe(workspace, 0, {'parent':'raw'})
        recovery = {'status':'draft_evaluated' if feedback.get('status') == 'complete' else 'draft_failed',
                    'reason':'agent timed out before submitting', 'feedback':feedback}
        if feedback.get('status') != 'complete':
            return {**session, 'timeout_recovery':recovery}
    else:
        return session
    return {**session, 'original_agent_error':session['agent_error'], 'agent_error':None,
            'timeout_recovery':recovery}


def search(args, root, task, anchor, bank, tools, memory, history, previous, scale_by_id):
    """Run one initial research epoch; use the same pooled objective everywhere."""
    root=Path(root);record=root/'epochs/e000';record.mkdir(parents=True,exist_ok=True)
    warm=historical_windows(task,args.max_items,args.research_windows,anchor)
    folds=sorted(warm,reverse=True)
    if len(folds)!=args.research_windows:
        raise ValueError(f'Expected {args.research_windows} mature research windows, got {len(folds)}')
    write(record/'SPLITS.json',{'research_offsets':folds,'selection_offsets':[],
          'anchor_cutoff':str(anchor.cutoff)})
    views={k:make_view(warm[k],task) for k in folds}
    evaluations={k:EvaluationContext(warm[k],task) for k in folds}
    caches={k:{} for k in folds};scores={};baseline={}

    def status(name,**values):
        write(root/'STATUS.json',{'phase':name,'epoch':0,'pid':os.getpid(),'at':time.time(),**values})

    def evaluate(name):
        rows=[]
        # Each immutable candidate and each probe starts a fresh chronological run.
        online_state = None
        provider = getattr(args, "full_history", None)
        for k in folds:
            status('evaluate',program=name,fold=k)
            view=views[k]
            visible = memory.visible(view)
            if provider is not None:
                from .timersi_full_history import merge_history
                visible = merge_history(provider, view, visible)
            state_record = {"source": "__online_state__", "state": online_state}
            if provider is not None and name != "raw": visible.append(state_record)
            with tools.record_native_calls() as native_calls:
                forecast=bank.predict(name,view,tools,visible,caches[k])
            if "next_state" in state_record:
                online_state = state_record["next_state"]
            evaluation=evaluations[k].prepare(forecast)
            truth=evaluation.arrays['y_true']
            scales=[scale_by_id[str(item['id'])] for item in view.items]
            metrics=point_errors(forecast.point,truth,scales)
            metrics['per_channel']=channel_errors(forecast.point,truth,scales,[item['id'] for item in view.items])
            guard=getattr(forecast,'numerical_guard',{})
            folder=record/'judge'/f'fold-{k}'/name;folder.mkdir(parents=True,exist_ok=True)
            np.savez_compressed(folder/'predictions.npz',point=forecast.point,quantiles=forecast.quantiles)
            publish_native_calls(record/'R-native'/f'fold-{k}',native_calls,tools.checkpoint)
            write(folder/'METRICS.json',metrics);write(folder/'NUMERICAL-GUARD.json',guard)
            rows.append({'offset':k,'metrics':metrics,'numerical_guard':guard})
            memory.observe(f'e000-fold-{k}-{name}',bank.memory_source(name),view,forecast,truth)
        pooled=aggregate([row['metrics'] for row in rows])
        if name=='raw': baseline.update(pooled)
        combined=objective(pooled,baseline)
        return {'point_objective':combined,'nMAE':pooled['nMAE'],'nMSE':pooled['nMSE'],
                'per_channel':aggregate_channels([row['metrics']['per_channel'] for row in rows]),
                'raw_point_baseline':dict(baseline),'folds':rows}

    with phase('research_including_probes'):
        raw=evaluate('raw');scores['raw']=raw['point_objective']
        public=publish(record/'public-research',views,folds,warm,caches,task)
        if getattr(args, 'full_history', None) is not None:
            from .timersi_full_history import publish_local_history
            publish_local_history(public, args.full_history, views[folds[-1]])
        # FEV's metadata must not present its metric as this task's objective.
        import json
        index_path=public/'INDEX.json';index=json.loads(index_path.read_text())
        for fold in index['folds']:fold['metrics']=[]
        index['objective']='equal relative pooled nMAE and nMSE against Raw'
        write(index_path,index);write(public/'POINT-SCALES.json',scale_by_id)
        shutil.copy2(Path(__file__).with_name('timersi_eia_point_research_helper.py'),public/'point_objective.py')
        (public/'POINT-OBJECTIVE.md').write_text(
            'Use point_objective.py score_all(directory, forecasts), supplying every research offset. '
            'It returns pooled nMAE, nMSE, Raw denominators and point_objective.\n')
        first=views[folds[0]]
        packet={'task':args.task,'task_facts':first.facts,'epoch':0,'targets':first.targets,'frequency':first.frequency,
            'research_design':'old-style','backbone':args.backbone,
            'context_comparison':context_comparison(views,make_view(anchor,task)),
            'current_forecast_inputs':tools.scene(make_view(anchor,task)),
            'research_contexts':{str(k):tools.scene(views[k]) for k in folds},
            'horizon':first.horizon,'seasonality':first.seasonality,'raw_research':raw,
            'incumbent_point_objective':scores['raw'],'objective':'equal_relative_pooled_nMAE_nMSE',
            'research_arrays':'research-data/INDEX.json','selection_windows':0,
            'max_history_days': getattr(getattr(args, 'full_history', None), 'max_history_days', None),
            'history_protocol': 'strictly mature baseline history per fold; optional online JSON state' if getattr(args, 'full_history', None) is not None else 'existing research memory'}
        packet['research_phase'] = 'train'
        packet['train_probe_instructions'] = args.train_probe_instructions
        if getattr(args, 'trigger_experience', None) is not None:
            experience = args.trigger_experience
            packet['trigger_profile'] = experience['profile']
            packet['experience_retrieval'] = experience['retrieval']
            packet['experience_guidance'] = ('Retrieved cases are fallible historical experience, not proof. '
                'Follow the task constraints and evaluate any proposed change with the existing research protocol.')
        from timersi_u1.interactive import interactive_session,freeze_program
        incumbent='raw'
        def register_probe(workspace,i,request,restore=False):
            nonlocal incumbent
            if restore: raise ValueError('This research-only run does not replay a prior session')
            folder=root/'iterations'/f'e000-iter-{i:03d}';folder.mkdir(parents=True,exist_ok=True)
            parent='raw'
            if request.get('parent') not in (None, 'raw'):
                raise ValueError('Each train probe must start from raw')
            try:
                if parent not in scores: raise ValueError('Parent must be a completed research candidate')
                code,files=freeze_program(workspace,folder)
                write(folder/'PROBE-REQUEST.json',{'iteration':i,'parent':parent,'epoch':0})
                name=f'e000_candidate_{i:03d}';bank.add(name,code,parent,files)
                result=evaluate(name);scores[name]=result['point_objective']
                incumbent=min(scores,key=scores.get)
                feedback={'epoch':0,'iteration':i,'parent':parent,'results':{name:result},
                    'research_incumbent':incumbent,'incumbent_objective':scores[incumbent],
                    'status':'complete','transport':'interactive_probe'}
            except Exception:
                import traceback
                feedback={'epoch':0,'iteration':i,'parent':parent,'status':'failed',
                    'transport':'interactive_probe','traceback':traceback.format_exc()}
            write(folder/'R-FEEDBACK.json',feedback);history.append(feedback);previous.append(folder)
            write(root/'PROGRAM-BANK.json',bank.records)
            archive=workspace/'archive'/f'probe-{i:03d}'
            shutil.copytree(folder,archive,dirs_exist_ok=True)
            for name in feedback.get('results',{}):
                for k in folds:
                    shutil.copytree(record/'judge'/f'fold-{k}'/name,
                        archive/'R-predictions'/f'fold-{k}'/name,dirs_exist_ok=True)
                    shutil.copytree(record/'R-native'/f'fold-{k}',
                        archive/'R-native'/f'fold-{k}',dirs_exist_ok=True)
            # Each new branch begins from Raw; earlier frozen programs remain in archive/.
            (workspace/'parent.py').write_text(export_program(bank,'raw'))
            program = workspace/'program'
            shutil.rmtree(program)
            program.mkdir()
            (program/'candidate.py').write_text(export_program(bank,'raw'))
            status('interactive_agent',probe=i,incumbent=incumbent)
            return {'status':feedback['status'],'probe':i,'parent':parent,
                'next_probe_instructions':args.train_probe_instructions,
                'results':{name:{'point_objective':value['point_objective'],'nMAE':value['nMAE'],
                    'per_channel':value['per_channel'],
                    'nMSE':value['nMSE'],'raw_point_baseline':value['raw_point_baseline'],
                    'folds':[{'offset':row['offset'],'metrics':row['metrics'],
                              'numerical_guard':row['numerical_guard']} for row in value['folds']]}
                    for name,value in feedback.get('results',{}).items()},
                'incumbent':incumbent,'incumbent_objective':scores[incumbent],
                'archive':f'archive/probe-{i:03d}','error':feedback.get('traceback')}
        status('interactive_agent',probe_budget=args.iterations,incumbent=incumbent)
        session=interactive_session(record/'agent-session',packet,history,export_program(bank,'raw'),
            previous,public,args.iterations,register_probe,args.model,args.effort,
            timeout=args.iterations*args.agent_timeout,vertex_project=args.vertex_project,
            vertex_region=args.vertex_region)
        if session.get('agent_error'):
            from .timersi_eia_point_search import is_agent_timeout
            if not is_agent_timeout(session,record/'agent-session'):
                raise RuntimeError('Research agent failed: '+session['agent_error'])
            session={**session,'timeout_fallback':'Retain completed probes and Raw.'}
        result={'epoch':0,'selected':incumbent,'point_scores':scores,'raw_research':raw,
            'research_offsets':folds,'selection_offsets':[],
            'probe_requests':session.get('probe_requests',0),'agent_session':session,
            'scope':'research only; no independent selection'}
        write(record/'RESEARCH-RESULT.json',result);write(root/'RESEARCH-RESULT.json',result)
        (record/'selected_program.py').write_text(export_program(bank,incumbent))
        status('research_complete',selected=incumbent,probe_requests=result['probe_requests'])
        return incumbent,result
