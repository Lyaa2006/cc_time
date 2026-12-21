"""Frozen EIA h24 online MLP + rescore + q85 3-of-7 candidate trigger.

The object produces candidates only. Search in-flight suppression, cooldown,
publication, budgets, and actual label delivery belong to the TTA scheduler.
"""
from __future__ import annotations
from collections import deque
from dataclasses import asdict
from pathlib import Path
import torch
from .core import Config
from .runtime import OnlineTrigger

DAY_NS=86_400_000_000_000
WINDOW=7
MIN_HITS=3
COOLDOWN_DAYS=28


def frozen_config():
    """The experiment's exact EIA h24 policy, including seed and MLP settings."""
    return Config(horizon=24,seed=7,score_quantile=.85,score_history=100,
                  calibration_mode='rescore',max_train_channels=None)


class EIAFixedTrigger:
    """Causal single-version MLP and chronological binary-decision accumulator."""
    dataset_id='eia930'
    stride_hours=24
    def __init__(self, runtime=None):
        self.runtime=runtime or OnlineTrigger(frozen_config())
        if self.runtime.config != frozen_config():
            raise ValueError('runtime does not match the frozen EIA q85 policy')
        self.flags=deque(maxlen=WINDOW)
        self.version=None
        self.last_cutoff=None

    @property
    def config(self):
        """Expose the MLP horizon to the shared rolling adapter."""
        return self.runtime.config

    def issue(self, **kwargs):
        """Issue one h24 daily forecast; return a TTA *candidate*, not a request.

        On a forecaster version change or daily-grid gap, earlier high-risk flags
        are discarded. MLP weight updates do not rewrite prior binary decisions.
        """
        version=kwargs.get('version');cutoff=int(kwargs['cutoff_ns'])
        if int(kwargs['target_end_ns']) < cutoff + DAY_NS:
            raise ValueError('EIA h24 target cannot mature before its 24-hour horizon')
        raw=self.runtime.issue(**kwargs)
        if version!=self.version or (self.last_cutoff is not None and cutoff-self.last_cutoff!=DAY_NS):
            self.flags.clear()
        self.version=version;self.last_cutoff=cutoff
        self.flags.append(bool(raw['trigger']) if raw['status']=='ready' else None)
        ready=len(self.flags)==WINDOW and all(x is not None for x in self.flags)
        count=sum(x is True for x in self.flags)
        return {**raw, 'status':('ready' if ready else raw['status'] if raw['status']!='ready' else 'accumulation_warmup'),
                'trigger':bool(ready and count>=MIN_HITS),'single_window_trigger':raw['trigger'],
                'single_window_status':raw['status'],'high_count':count,
                'accumulation_window':WINDOW,'accumulation_min_hits':MIN_HITS,
                'decision_kind':'candidate'}

    def observe(self, **kwargs):
        """Deliver only complete forecast feedback strictly before `now_ns`."""
        return self.runtime.observe(**kwargs)

    def save(self, path):
        """Save model, replay, optimizer, RNG, pending forecasts and gate state.

        The caller must separately persist pending ground truth and scheduler
        state, including in-flight search and request/publication cooldown.
        """
        path=Path(path);rt=self.runtime
        state={k:v for k,v in rt.__dict__.items() if k not in ('model','optimizer','rng','config')}
        payload={'config':asdict(rt.config),'model':rt.model.state_dict(),'optimizer':rt.optimizer.state_dict(),
                 'rng':rt.rng.bit_generator.state,'runtime':state,
                 'eia_fixed_gate':{'schema':'eia_q85_3of7.v1','flags':list(self.flags),
                                   'version':self.version,'last_cutoff':self.last_cutoff}}
        temp=path.with_name(path.name+'.tmp');torch.save(payload,temp);temp.replace(path)

    @classmethod
    def load(cls,path):
        # As with OnlineTrigger.load, only load trusted torch checkpoints.
        payload=torch.load(Path(path),map_location='cpu',weights_only=False)
        gate=payload.get('eia_fixed_gate')
        if not isinstance(gate,dict) or gate.get('schema')!='eia_q85_3of7.v1':
            raise ValueError('checkpoint does not contain the frozen EIA gate')
        result=cls(OnlineTrigger.load(path))
        flags=gate.get('flags')
        if not isinstance(flags,list) or len(flags)>WINDOW or any(x is not None and type(x) is not bool for x in flags):
            raise ValueError('invalid stored accumulator')
        result.flags=deque(flags,maxlen=WINDOW);result.version=gate.get('version');result.last_cutoff=gate.get('last_cutoff')
        if result.version!=result.runtime.version or result.last_cutoff!=result.runtime.last_issue:
            raise ValueError('gate state is inconsistent with MLP state')
        return result


class EIARequestCooldown:
    """Research replay's 28-day request-time cooldown, with no budget cap.

    Invoke only after the external scheduler has established that a request
    can actually be launched. It does not model in-flight search or publication.
    """
    def __init__(self, *, last_request_ns=None, last_decision_ns=None):
        self.last_request_ns=last_request_ns
        self.last_decision_ns=last_decision_ns
        if last_request_ns is not None and last_decision_ns is not None and last_request_ns>last_decision_ns:
            raise ValueError('request cannot follow the last decision')

    def decide(self, now_ns, candidate):
        now_ns=int(now_ns)
        if self.last_decision_ns is not None and now_ns<=self.last_decision_ns:
            raise ValueError('scheduler decision times must increase')
        if self.last_request_ns is not None and now_ns<self.last_request_ns:
            raise ValueError('decision precedes last request')
        self.last_decision_ns=now_ns
        if not candidate:return False, 'below_threshold'
        if self.last_request_ns is not None and now_ns-self.last_request_ns<COOLDOWN_DAYS*DAY_NS:
            return False, 'cooldown'
        self.last_request_ns=now_ns
        return True, 'request'

    def state(self):
        return {'last_request_ns':self.last_request_ns,'last_decision_ns':self.last_decision_ns,
                'cooldown_days':COOLDOWN_DAYS,'starts_at':'actual_request'}

    @classmethod
    def from_state(cls,state):
        if state.get('cooldown_days')!=COOLDOWN_DAYS or state.get('starts_at')!='actual_request':
            raise ValueError('incompatible cooldown state')
        return cls(last_request_ns=state.get('last_request_ns'),last_decision_ns=state.get('last_decision_ns'))
