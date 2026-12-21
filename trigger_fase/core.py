"""FASE-inspired channel-independent performance-risk ranking primitives."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

@dataclass(frozen=True)
class Config:
    horizon: int = 24
    hidden1: int = 2048
    hidden2: int = 128
    eps: float = 1e-6
    min_history_observations: int = 2
    recent_errors: int = 28
    min_recent_errors: int = 3
    replay_capacity: int = 3000
    warmup_records: int = 100
    initial_epochs: int = 10
    update_every: int = 25
    update_batches: int = 25
    batch_size: int = 256
    learning_rate: float = 1e-3
    weight_decay: float = 1e-5
    score_quantile: float = .99
    inference_batch_channels: int = 512
    calibration_mode: str = "rescore"  # re-evaluate historical inputs after updates
    score_history: int = 100
    min_score_history: int = 10
    seed: int = 7
    # Fixed subset used only for training; None keeps all channels.
    max_train_channels: int | None = None
    def __post_init__(self):
        ints=(self.horizon,self.hidden1,self.hidden2,self.min_history_observations,self.recent_errors,
              self.min_recent_errors,self.replay_capacity,self.warmup_records,self.initial_epochs,
              self.update_every,self.update_batches,self.batch_size,self.inference_batch_channels,self.score_history,self.min_score_history)
        if any(v < 1 for v in ints) or self.eps <= 0 or not 0 < self.score_quantile < 1:
            raise ValueError('invalid trigger configuration')
        if self.min_recent_errors > self.recent_errors or self.min_score_history > self.score_history:
            raise ValueError('minimum exceeds capacity')
        if self.warmup_records > self.replay_capacity or self.warmup_records < 2:
            raise ValueError('warmup_records must fit replay and allow pairs')
        if self.calibration_mode not in ('reset', 'rescore'):
            raise ValueError('calibration_mode must be reset or rescore')
        if self.max_train_channels is not None and self.max_train_channels < 1:
            raise ValueError('max_train_channels must be positive')


def encode_history(history: np.ndarray, cfg: Config):
    """[B,8H,C] -> [B,C,16H], with zero-filled missing observations."""
    x=np.asarray(history,dtype=np.float32)
    if x.ndim != 3 or x.shape[1] != 8*cfg.horizon or x.shape[2] < 1:
        raise ValueError('expected history [batch, 8*horizon, channels]')
    x=x.transpose(0,2,1); mask=np.isfinite(x); valid=mask.sum(axis=-1)>=cfg.min_history_observations
    # Explicit loops avoid all-NaN warnings; population std is used.
    result=np.zeros_like(x)
    for b,c in zip(*np.nonzero(valid)):
        values=x[b,c,mask[b,c]]; center=np.median(values); scale=max(float(np.std(values)),cfg.eps)
        result[b,c,mask[b,c]]=(values-center)/scale
    return np.concatenate([result,mask.astype(np.float32)],axis=-1),valid

class RiskMLP(nn.Module):
    def __init__(self,cfg:Config):
        super().__init__(); self.cfg=cfg
        self.net=nn.Sequential(nn.Linear(16*cfg.horizon,cfg.hidden1),nn.ReLU(),
                               nn.Linear(cfg.hidden1,cfg.hidden2),nn.ReLU(),nn.Linear(cfg.hidden2,1))
    def forward(self,encoded):
        if encoded.ndim!=3 or encoded.shape[-1]!=16*self.cfg.horizon:
            raise ValueError('expected encoded [batch, channels, 16*horizon]')
        b,c,_=encoded.shape
        return self.net(encoded.reshape(b*c,-1)).reshape(b,c)


def pairwise_loss(left_score,right_score,left_r,right_r):
    delta=left_r-right_r
    return (delta.abs()*F.softplus(-delta.sign()*(left_score-right_score))).mean()
