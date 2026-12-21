"""Chronological pipeline search around a locally available frozen Chronos-2.

Contexts are producer-supplied issue-time snapshots; timestamp checks cannot
establish their provenance. The candidate is a single self-contained module.
"""
from __future__ import annotations

import time
from pathlib import Path
import numpy as np

from .online_sandbox import execute
from .online_tta import HistoricalTask

PIPELINE_BASELINE = '''import numpy as np
def pipeline(context, history, baseline, forecast):
    return np.asarray(baseline)
'''

PIPELINE_EVALUATOR = r'''import numpy as np
from candidate import pipeline

train = np.load('/data/train.npz', allow_pickle=False)
context = np.load('/data/context.npy', allow_pickle=False)
baseline = np.load('/data/eval_base.npy', allow_pickle=False)
history = {k: train[k] for k in train.files}

def forecast(values):
    """Frozen Chronos-2 on [time, channel] context; returns [1, channel, horizon]."""
    values = np.asarray(values, dtype=np.float32)
    if values.ndim != 2 or values.shape[1] < 1 or len(values) == 0:
        raise ValueError('forecast context must be [time, channel]')
    import torch
    from chronos import BaseChronosPipeline
    if not hasattr(forecast, 'model'):
        forecast.model = BaseChronosPipeline.from_pretrained('/model', device_map='cpu', local_files_only=True)
    with torch.inference_mode():
        q, _ = forecast.model.predict_quantiles(inputs=[np.ascontiguousarray(values.T)],
            prediction_length=baseline.shape[-1], batch_size=1, cross_learning=False, quantile_levels=[0.5])
    return q[0].detach().float().cpu().numpy()[None, ..., 0]

prediction = np.asarray(pipeline(context, history, baseline, forecast), dtype=np.float64)
if prediction.shape != baseline.shape or not np.isfinite(prediction).all():
    raise ValueError('pipeline must return finite predictions with the baseline shape')
np.save('/work/prediction.npy', prediction)
'''


def pipeline_evaluator(fixed_context_steps=None):
    """Build an evaluator that enforces the model input length when requested."""
    if fixed_context_steps is None:
        return PIPELINE_EVALUATOR
    if not isinstance(fixed_context_steps, int) or fixed_context_steps < 1:
        raise ValueError('fixed_context_steps must be a positive integer')
    marker = "    import torch\n"
    guard = (f"    if values.shape[0] != {fixed_context_steps}:\n"
             f"        raise ValueError('forecast context must have exactly {fixed_context_steps} time steps')\n")
    return PIPELINE_EVALUATOR.replace(marker, guard + marker, 1)


def validate_contexts(ledger):
    if ledger.contexts is None:
        raise ValueError('pipeline mode requires ledger contexts and context_available_at')
    if ledger.predictions.ndim != 3 or ledger.contexts.shape[2] != ledger.predictions.shape[1]:
        raise ValueError('pipeline mode requires forecasts [origin, channel, horizon] and matching contexts')


class PipelineTask(HistoricalTask):
    def __init__(self, api, out, ledger, cases, protocol, deadline, objective, contexts, checkpoint, *, fixed_context_steps=None):
        super().__init__(api, out, ledger, cases, protocol, deadline, objective)
        validate_contexts(ledger)
        if contexts is not ledger.contexts:
            raise ValueError('pipeline contexts must come from the validated ledger')
        self.fixed_context_steps = fixed_context_steps
        self.evaluator = pipeline_evaluator(fixed_context_steps)
        if fixed_context_steps is not None and ledger.contexts.shape[1] != fixed_context_steps:
            raise ValueError(f'ledger contexts must have exactly {fixed_context_steps} time steps')
        self.checkpoint = Path(checkpoint).resolve()
        self.external_search_used=False
        if not self.checkpoint.is_dir():raise ValueError('pipeline checkpoint must be an existing directory')
        self.research_dir=self.out/'research_data';self.research_dir.mkdir(parents=True,exist_ok=True)
        earliest=self.ledger.issue_times[min(c.index for c in cases)]
        idx=self.ledger.train_indices(earliest,56,1)
        tr,ty=self.ledger.training(idx)
        np.savez_compressed(self.research_dir/'history.npz',base=tr,target=ty,
            issue_times=self.ledger.issue_times[idx],label_available_at=self.ledger.label_available_at[idx],
            contexts=self.ledger.contexts[idx])

    def prepare(self, **kwargs):
        state, info = super().prepare(**kwargs)
        info[self.api['TASK_DESCRIPTION']] = (
            'Your task is to research and deliver a complete forecasting pipeline around the frozen local Chronos-2 backbone, '
            'not just a correction applied to a cached forecast. Consider the entire path from issue-time '
            'observations to final forecasts: data preparation, representations and features, selection of '
            'historical context and channel groups for Chronos-2, model inference, inverse transforms, '
            'forecast combination, and output calibration. These are possible design choices, not a '
            'prescribed sequence or mandatory template. Form hypotheses based on the available data and '
            'compare complete runnable pipelines against the frozen baseline on the shared feedback. '
            'In particular, investigate and evaluate at least one meaningful backbone-input change '
            '(for example context length, input transformation or channel grouping) with an actual '
            'forecast(...) call; cached baseline predictions do not represent changed model inputs. '
            'Also consider postprocessing or combinations if warranted. Select the final pipeline '
            'according to measured feedback, including the unchanged baseline when alternatives fail; '
            'do not force an input-side method into the final result. '
            'Develop candidate.py defining pipeline(context, history, baseline, forecast) in your workspace. '
            'context is issue-time raw data [time, channel], oldest first, potentially with NaNs. '
            'history is a dict with base and target arrays [origin, channel, horizon] containing only labels '
            'mature by this issue; issue_times and label_available_at are datetime64 arrays; '
            'current_issue_time and frequency_seconds are scalar metadata. '
            'baseline is the cached frozen forecast [1, channel, horizon]. '
            'forecast(context) runs the frozen Chronos-2 on a chosen [time, channel] context and returns '
            '[1, channel, horizon] for the supplied channels; map them back to baseline order. '
            'You may preprocess data, construct features, choose context and channel groups, '
            'call forecast and postprocess predictions. Model weights must remain frozen. '
            'You may inspect /research/history.npz with run_python; it contains the latest 56 matured '
            'prediction origins before the earliest of the seven evaluation origins, plus their long raw contexts. '
            'Prioritize recent 7, 14 or 28 origins and compare against the longer history when useful. '
            'Choose the adaptation history as appropriate; the raw context can be much longer. '
            'Do not use web information or external observations unavailable at the origin being evaluated. '
            'Return a finite array with baseline shape. Use only supplied data, no network. '
            'Each historical origin is evaluated separately, with its own causally available data. '
            'Feedback is reused for search and is not independent validation. '
            f'{self.objective.direction.capitalize()} aggregate {self.objective.metric}.')
        if self.fixed_context_steps is not None:
            length = self.fixed_context_steps
            info[self.api['TASK_DESCRIPTION']] = (
                'Develop a forecasting pipeline around frozen Chronos-2. '
                f'The experiment fixes each raw context to exactly {length} hourly steps. '
                f'Every forecast(...) input must have exactly {length} time steps; '
                'do not choose, extend, truncate or reconstruct a different lookback window. '
                'Within that fixed window you may preprocess observations, construct features '
                'and channel groups, and postprocess the forecast. Preserve the baseline target '
                'channel order, horizon and units. Do not use external observations. '
                'Develop candidate.py defining pipeline(context, history, baseline, forecast). '
                'context is [time, channel], oldest first; baseline is [1, channel, horizon]. '
                'forecast takes [time, channel] and returns [1, channel, horizon]. '
                'history provides earlier issued baseline predictions and fully matured targets '
                'for online TTA; their availability is a separate declared experimental setting. '
                'Do not reconstruct a longer raw model input from history. '
                f'/research/history.npz contains the latest 56 matured origins with {length}-step '
                'raw contexts before the earliest feedback origin. Each evaluation origin uses '
                'only information available then. The repeated feedback is not an independent test. '
                f'{self.objective.direction.capitalize()} aggregate {self.objective.metric}.'
            )
        return state, info

    def _sandbox(self, code, *, base, history, full_history, tag):
        self.counter += 1
        result = execute(code, out=self.out, data_dir=self.data_dir, counter=self.counter,
                         deadline=self.deadline, base=base, history=history, full_history=full_history,
                         tag=tag, evaluator=self.evaluator, checkpoint=self.checkpoint,
                         allowed_data_files=('train.npz','context.npy','eval_base.npy'))
        if result[-1] and time.monotonic() >= self.deadline:self.stop_requested=True
        return result

    def evaluate(self, code):
        # HistoricalTask serializes evaluation under its lock. Set context and
        # metadata inside the same lock by implementing the per-case loop here.
        preds=[]; targets=[]; masks=[]; per=[]; outputs=[]; elapsed=0.0
        with self.lock:
            for case in self.cases:
                idx=case.train_indices; tr,ty=self.ledger.training(idx)
                np.savez_compressed(self.data_dir/'train.npz',base=tr,target=ty,
                    issue_times=self.ledger.issue_times[idx],label_available_at=self.ledger.label_available_at[idx],
                    current_issue_time=self.ledger.issue_times[case.index],frequency_seconds=self.ledger.frequency_seconds)
                np.save(self.data_dir/'context.npy',self.ledger.contexts[case.index],allow_pickle=False)
                ev=self.ledger.predictions[case.index:case.index+1]
                pred,msg,seconds,exit_code,timed=self._sandbox(code,base=ev,history=np.empty(0),full_history=np.empty(0),tag='pipeline')
                elapsed+=seconds;outputs.append(msg[-1000:])
                if pred is None:return None,{'error':'candidate execution failed','exit_code':exit_code,
                    'timed_out':timed,'output':msg[-2000:],'elapsed':elapsed}
                target=self.ledger.targets[case.index:case.index+1];mask=self.ledger.valid_mask[case.index:case.index+1]
                per.append({'issue_time':str(self.ledger.issue_times[case.index]),'metrics':self.protocol.score(pred,target,mask)})
                preds.append(pred);targets.append(target);masks.append(mask)
        score=self.protocol.score(np.concatenate(preds),np.concatenate(targets),np.concatenate(masks))
        self.objective.value(score)
        return {'metrics':score,'per_window':per},{'elapsed':elapsed,'output':'\n'.join(outputs)}


def apply_pipeline(ledger, registry_dir, issue_time, baseline, context, *, checkpoint,
                   context_available_at, history_windows=56, min_history=1, timeout=600, fixed_context_steps=None):
    """Run a published pipeline using an explicitly timestamped current context."""
    import tempfile
    from .online_ledger import timestamp
    from .online_registry import Registry
    registry=Registry(registry_dir,ledger);active=registry.active();ev=np.asarray(baseline)
    if ev.shape != (1,*ledger.predictions.shape[1:]) or not np.isfinite(ev).all():raise ValueError('invalid baseline')
    if active is None:return ev.copy(),{'status':'baseline'}
    if not active[0].get('pipeline',False):raise ValueError('active artifact is an adapter; use apply_active')
    if timestamp(issue_time)<timestamp(active[0]['published_at']):raise ValueError('pipeline not yet published')
    if timestamp(context_available_at)>timestamp(issue_time):raise ValueError('current context unavailable at issue')
    context=np.asarray(context)
    if context.ndim!=2 or ledger.predictions.ndim!=3 or context.shape[1]!=ledger.predictions.shape[1] or not len(context):
        raise ValueError('context must be [time, channel] matching ledger')
    if fixed_context_steps is not None and len(context) != fixed_context_steps:
        raise ValueError(f'context must have exactly {fixed_context_steps} time steps')
    idx=ledger.train_indices(issue_time,history_windows,min_history);tr,ty=ledger.training(idx)
    with tempfile.TemporaryDirectory(prefix='pipeline-',dir=registry.root) as tmp:
        out=Path(tmp);data=out/'data';data.mkdir()
        np.savez_compressed(data/'train.npz',base=tr,target=ty,issue_times=ledger.issue_times[idx],
                            label_available_at=ledger.label_available_at[idx],current_issue_time=timestamp(issue_time),
                            frequency_seconds=ledger.frequency_seconds)
        np.save(data/'context.npy',context,allow_pickle=False)
        pred,msg,_,_,_=execute(active[1],out=out,data_dir=data,counter=1,deadline=time.monotonic()+timeout,
            base=ev,history=np.empty(0),full_history=np.empty(0),tag='pipeline',
            evaluator=pipeline_evaluator(fixed_context_steps),checkpoint=checkpoint,
            allowed_data_files=('train.npz','context.npy','eval_base.npy'))
        if pred is None:raise RuntimeError('pipeline execution failed: '+msg[-1000:])
    return pred,{'status':'adapted','sha256':active[0]['sha256'],'published_at':active[0]['published_at']}
