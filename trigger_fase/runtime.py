"""Causal delayed-feedback risk ranker. Times are integer nanoseconds in UTC."""
from __future__ import annotations
from collections import deque
from dataclasses import asdict
from pathlib import Path
import math
import numpy as np
import torch
from .core import Config, RiskMLP, encode_history, pairwise_loss

class OnlineTrigger:
    def __init__(self, config: Config):
        self.config=config
        torch.manual_seed(config.seed)
        self.model=RiskMLP(config)
        self.optimizer=torch.optim.AdamW(self.model.parameters(),lr=config.learning_rate,weight_decay=config.weight_decay)
        self.rng=np.random.default_rng(config.seed)
        self.replay=deque(maxlen=config.replay_capacity); self.pending={}; self.references={}
        self.scores=deque(maxlen=config.score_history); self.calibration_inputs=deque(maxlen=config.score_history); self.version=None; self.channel_count=None
        self.train_channels=None; self.trained=False; self.since_update=0; self.last_issue=None
        self.last_feedback_origin={}; self.completed=0; self.updates=0; self.last_feedback_now=None; self.seen_ids=set()

    def _set_version(self,version):
        if not isinstance(version,str) or not version: raise ValueError('version must be a nonempty string')
        if version != self.version:
            self.version=version; self.scores.clear(); self.calibration_inputs.clear()
        if version not in self.references:
            self.references[version]=[deque(maxlen=self.config.recent_errors) for _ in range(self.channel_count)]

    def issue(self, *, event_id, version, cutoff_ns, history_end_ns, history, pre_adapt_forecast, target_end_ns):
        """Capture forecasts before adaptation. Input history ends before cutoff.

        Times are UTC integer nanoseconds. The caller provides actual availability times;
        target_end_ns is when the full forecast outcome can first be known.
        """
        cutoff_ns=int(cutoff_ns);history_end_ns=int(history_end_ns);target_end_ns=int(target_end_ns)
        if not isinstance(event_id,str) or not event_id or event_id in self.seen_ids:
            raise ValueError('event_id must be unique among pending forecasts')
        if self.last_issue is not None and cutoff_ns<=self.last_issue: raise ValueError('issue times must increase')
        if self.last_feedback_now is not None and cutoff_ns<self.last_feedback_now: raise ValueError('issue precedes processed feedback')
        if history_end_ns>=cutoff_ns or target_end_ns<=cutoff_ns: raise ValueError('invalid causal time boundaries')
        h=np.asarray(history,np.float32); p=np.asarray(pre_adapt_forecast,np.float32)
        if h.ndim!=2 or h.shape[0]!=8*self.config.horizon or p.shape!=(self.config.horizon,h.shape[1]):
            raise ValueError('history [8H,C] and pre-adaptation forecast [H,C] required')
        if not np.isfinite(p).any(): raise ValueError('forecast has no finite values')
        if self.channel_count is None:
            self.channel_count=h.shape[1]
            k=self.channel_count if self.config.max_train_channels is None else min(self.channel_count,self.config.max_train_channels)
            self.train_channels=np.sort(self.rng.choice(self.channel_count,k,replace=False))
        if h.shape[1]!=self.channel_count: raise ValueError('channel identity and order must remain fixed')
        self._set_version(version)
        encoded,valid=encode_history(h[None],self.config); encoded=encoded[0];valid=valid[0]
        refs=self.references[version]
        baseline=np.array([np.mean(q) if len(q)>=self.config.min_recent_errors else np.nan for q in refs],np.float32)
        score=None; threshold=None; trigger=False; status='model_warmup'; channel_scores=None
        if self.trained and valid.any():
            self.model.eval()
            with torch.inference_mode():
                usable=encoded[valid]; parts=[]
                for start in range(0,len(usable),self.config.inference_batch_channels):
                    part=usable[start:start+self.config.inference_batch_channels]
                    parts.append(self.model(torch.from_numpy(part[None])).numpy()[0])
            values=np.concatenate(parts);channel_scores=np.full(self.channel_count,np.nan,np.float32)
            channel_scores[valid]=values;score=float(values.mean())
            if len(self.scores)>=self.config.min_score_history:
                threshold=float(np.quantile(self.scores,self.config.score_quantile));trigger=score>threshold;status='ready'
            else: status='threshold_warmup'
            self.scores.append(score)
        elif self.trained: status='insufficient_history'
        # Current input is admitted only after the threshold comparison above.
        if self.config.calibration_mode=='rescore' and valid.any():
            self.calibration_inputs.append(encoded[valid].copy())
        # Copy before caller can mutate or adapt the forecast. Snapshot denominator at issue.
        idx=self.train_channels
        self.pending[event_id]={'origin':cutoff_ns,'target_end':target_end_ns,'version':version,
            'encoded':encoded[idx].copy(),'valid':valid[idx].copy(),'baseline':baseline[idx].copy(),
            'forecast':p.copy()}
        self.last_issue=cutoff_ns; self.seen_ids.add(event_id)
        return {'status':status,'trigger':bool(trigger),'risk_score':score,'threshold':threshold,
                'valid_channels':int(valid.sum()),'channel_scores':channel_scores,'model_revision':self.updates}

    def observe(self, *, event_id, target, available_at_ns, now_ns):
        """Consume a revealed target, update references and then replay/weights."""
        if event_id not in self.pending: raise ValueError('unknown or already completed event')
        p=self.pending[event_id]; available_at_ns=int(available_at_ns); now_ns=int(now_ns)
        if available_at_ns<p['target_end'] or available_at_ns>=now_ns:
            raise ValueError('full target must be available strictly before now')
        if self.last_issue is not None and now_ns < self.last_issue:
            raise ValueError('feedback time precedes latest issued decision')
        if self.last_feedback_now is not None and now_ns<self.last_feedback_now: raise ValueError('feedback processing times must not go backwards')
        version=p['version']; origin=p['origin']
        if origin<=self.last_feedback_origin.get(version,-1): raise ValueError('feedback must mature in origin order per version')
        target=np.asarray(target,np.float32)
        if target.shape!=p['forecast'].shape: raise ValueError('target shape differs from stored pre-adaptation forecast')
        mask=np.isfinite(target)&np.isfinite(p['forecast']); counts=mask.sum(axis=0)
        errors=np.where(mask,np.abs(np.where(mask,p['forecast'],0)-np.where(mask,target,0)),0).sum(axis=0)
        mae=np.divide(errors,counts,out=np.full(len(counts),np.nan,dtype=np.float64),where=counts>0)
        idx=self.train_channels; base=p['baseline']; valid=p['valid'] & np.isfinite(base) & np.isfinite(mae[idx])
        r=np.full(len(idx),np.nan,np.float32);r[valid]=mae[idx][valid]/(base[valid]+self.config.eps)
        # All-channel MAE reference is updated only after computing the issue-time ratio.
        for c in np.flatnonzero(np.isfinite(mae)): self.references[version][c].append(float(mae[c]))
        if valid.any(): self.replay.append({'version':version,'encoded':p['encoded'],'r':r})
        del self.pending[event_id]; self.last_feedback_origin[version]=origin; self.completed+=1; self.last_feedback_now=now_ns
        if valid.any(): self.since_update+=1
        updated=False
        if not self.trained and len(self.replay)>=self.config.warmup_records:
            steps=self.config.initial_epochs*max(1,math.ceil(len(self.replay)/self.config.batch_size))
            updated=self._train(steps)
            if updated: self.trained=True
        elif self.trained and self.since_update>=self.config.update_every:
            updated=self._train(self.config.update_batches)
        if updated:
            self.since_update=0;self.updates+=1;self.scores.clear()
            if self.config.calibration_mode=='rescore': self._rescore_calibration()
        return {'valid_training_channels':int(valid.sum()),'replay_records':len(self.replay),
                'updated':updated,'model_revision':self.updates}

    def _rescore_calibration(self):
        """Recompute prior-window global scores under current weights only."""
        self.model.eval(); self.scores.clear()
        if not self.calibration_inputs:
            return
        counts=np.asarray([len(x) for x in self.calibration_inputs],dtype=np.int64)
        channels=np.concatenate(tuple(self.calibration_inputs),axis=0)
        parts=[]
        with torch.inference_mode():
            for start in range(0,len(channels),self.config.inference_batch_channels):
                batch=channels[start:start+self.config.inference_batch_channels]
                parts.append(self.model(torch.from_numpy(batch[None])).numpy()[0])
        values=np.concatenate(parts)
        offsets=np.concatenate(([0],np.cumsum(counts)))
        self.scores.extend(float(values[offsets[i]:offsets[i+1]].mean()) for i in range(len(counts)))

    def _pairs(self):
        records=list(self.replay); groups={}
        for i,record in enumerate(records): groups.setdefault(record['version'],[]).append(i)
        candidates=[g for g in groups.values() if len(g)>=2]
        if not candidates: return None
        left=[];right=[];yl=[];yr=[]
        for _ in range(self.config.batch_size*8):
            if len(left)>=self.config.batch_size: break
            group=candidates[int(self.rng.integers(len(candidates)))]; a,b=self.rng.choice(group,2,replace=False)
            ra,rb=records[a],records[b]; eligible=np.flatnonzero(np.isfinite(ra['r']) & np.isfinite(rb['r']) & (ra['r']!=rb['r']))
            if not len(eligible):continue
            c=int(self.rng.choice(eligible));left.append(ra['encoded'][c]);right.append(rb['encoded'][c]);yl.append(ra['r'][c]);yr.append(rb['r'][c])
        if not left:return None
        return tuple(torch.from_numpy(np.asarray(x,np.float32)) for x in (left,right,yl,yr))

    def _train(self,steps):
        self.model.train(); updated=False
        for _ in range(steps):
            batch=self._pairs()
            if batch is None: break
            a,b,ra,rb=batch
            sa=self.model(a[:,None,:])[:,0];sb=self.model(b[:,None,:])[:,0]
            loss=pairwise_loss(sa,sb,ra,rb)
            if not torch.isfinite(loss): raise FloatingPointError('nonfinite ranking loss')
            self.optimizer.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(self.model.parameters(),1.0);self.optimizer.step();updated=True
        return updated

    def save(self,path):
        state={k:v for k,v in self.__dict__.items() if k not in ('model','optimizer','rng','config')}
        torch.save({'config':asdict(self.config),'model':self.model.state_dict(),'optimizer':self.optimizer.state_dict(),
                    'rng':self.rng.bit_generator.state,'runtime':state},Path(path))

    @classmethod
    def load(cls,path):
        obj=torch.load(Path(path),map_location='cpu',weights_only=False); runtime=cls(Config(**obj['config']))
        runtime.model.load_state_dict(obj['model']);runtime.optimizer.load_state_dict(obj['optimizer'])
        runtime.rng.bit_generator.state=obj['rng'];runtime.__dict__.update(obj['runtime']);return runtime
