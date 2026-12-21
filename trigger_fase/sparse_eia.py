"""Causal h24 EIA replay on pre-test cache and protocol-v3 test trajectory."""
import json, hashlib, time
from collections import deque
from pathlib import Path
import numpy as np
import torch
from .core import Config
from .data import iter_cache, ForecastRecord, SOURCE
from .runtime import OnlineTrigger

DAY=86400*10**9
START=int(np.datetime64('2025-10-01','ns').astype('int64'))
OUT=Path('outputs/fase_sparse_eia_v1')
TRAJ=Path('outputs/eia930_continuous_v3_20261204/h24/chronos2')

class SparsePolicy:
    """Cooldown starts at request; budget counts requests per explicitly bounded segment."""
    def __init__(self, cooldown_days=28, limit=5):
        self.cooldown=cooldown_days*DAY; self.limit=limit; self.last=None; self.count=0
    def reset_budget(self): self.count=0
    def decide(self, now, candidate):
        if not candidate:return False, 'below_threshold'
        if self.count>=self.limit:return False, 'budget'
        if self.last is not None and now-self.last<self.cooldown:return False, 'cooldown'
        self.last=now; self.count+=1; return True, 'fired'

def test_records(trajectory=TRAJ):
    trajectory=Path(trajectory)
    with np.load(SOURCE/'data/derived/energybench_eia930_load_v1/panel.npz') as z:
        times=z['times'].astype('datetime64[ns]').astype('int64'); values=z['observed_targets'].astype(np.float32)
        channels=json.loads(str(z['metadata'].item()))['channels']
    meta=json.loads((trajectory/'metadata.json').read_text()); assert channels==meta['channel_ids'] and meta['status']=='complete'
    issue=np.load(trajectory/'issue_times.npy').astype('datetime64[ns]').astype('int64')
    pred=np.load(trajectory/'predictions.npy'); targets=np.load(trajectory/'targets.npy'); mask=np.load(trajectory/'valid_mask.npy')
    available=np.load(trajectory/'label_available_at.npy').astype('datetime64[ns]').astype('int64')
    assert len(issue)==335 and np.all(np.diff(issue)==DAY) and issue[0]==START
    for i,t in enumerate(issue):
        j=np.searchsorted(times,t); assert times[j]==t and j>=192 and available[i]==t+DAY
        assert np.all(np.diff(times[j-192:j+24])==3600*10**9)
        y=np.where(mask[i].T,targets[i].T,np.nan).astype(np.float32)
        assert np.allclose(y,values[j:j+24],equal_nan=True)
        yield ForecastRecord(int(t),int(times[j-1]),int(available[i]),values[j-192:j].copy(),pred[i].T.copy(),y)

def main():
    OUT.mkdir(parents=True,exist_ok=True); torch.set_num_threads(2)
    rt=OnlineTrigger(Config(seed=7,score_quantile=.99)); pol=SparsePolicy(); pending=deque(); rows=[]; lookup={}
    # Validation budget begins at 2024-10-01. No resets at the test boundary except request count.
    val=int(np.datetime64('2024-10-01','ns').astype('int64')); boundary=None; started=time.monotonic()
    def run(rec, segment):
        nonlocal boundary
        now=rec.cutoff_ns
        while pending and pending[0][0]<now:
            available,eid,y=pending.popleft(); p=rt.pending[eid]; m=np.isfinite(y)&np.isfinite(p['forecast']); n=m.sum(0)
            mae=np.divide(np.where(m,np.abs(np.where(m,y,0)-np.where(m,p['forecast'],0)),0).sum(0),n,out=np.full(len(n),np.nan),where=n>0)
            base=p['baseline']; ok=p['valid']&np.isfinite(base)&np.isfinite(mae[rt.train_channels]);
            if ok.any():lookup[eid]['target']=float(np.mean(mae[rt.train_channels][ok]/(base[ok]+rt.config.eps)))
            rt.observe(event_id=eid,target=y,available_at_ns=available,now_ns=now)
        if segment!=boundary:
            pol.reset_budget(); boundary=segment
        eid=str(now); d=rt.issue(event_id=eid,version='chronos2_frozen',cutoff_ns=now,history_end_ns=rec.history_end_ns,history=rec.history,pre_adapt_forecast=rec.forecast,target_end_ns=rec.target_end_ns)
        fire,reason=pol.decide(now,d['trigger'])
        row=dict(date=str(np.datetime64(now,'ns'))[:10],segment=segment,status=d['status'],risk=d['risk_score'],threshold=d['threshold'],candidate=d['trigger'],fire=fire,reason=reason,target=None,revision=d['model_revision'])
        rows.append(row);lookup[eid]=row;pending.append((rec.target_end_ns,eid,rec.target))
    for i,rec in enumerate(iter_cache('eia930')):
        if rec.cutoff_ns>=START:break
        run(rec,'validation' if rec.cutoff_ns>=val else 'train')
        if (i+1)%500==0:print('train',i+1,'seconds',round(time.monotonic()-started),flush=True)
    rt.save(OUT/'pretest_checkpoint.pt')
    for rec in test_records():run(rec,'test')
    # Post-hoc outcomes only: do not update runtime or decisions.
    for _,eid,y in pending:
        p=rt.pending[eid]; m=np.isfinite(y)&np.isfinite(p['forecast']); n=m.sum(0)
        mae=np.divide(np.where(m,np.abs(np.where(m,y,0)-np.where(m,p['forecast'],0)),0).sum(0),n,out=np.full(len(n),np.nan),where=n>0);base=p['baseline'];ok=p['valid']&np.isfinite(base)&np.isfinite(mae[rt.train_channels])
        if ok.any():lookup[eid]['target']=float(np.mean(mae[rt.train_channels][ok]/(base[ok]+rt.config.eps)))
    (OUT/'rows.json').write_text(json.dumps(rows,indent=2,allow_nan=False)+'\n')
    for seg in ('validation','test'):
        subset=[r for r in rows if r['segment']==seg]; chosen=[r for r in subset if r['fire']]; eligible=[r for r in subset if r['status']=='ready' and r['target'] is not None]
        print(seg,'n',len(subset),'candidate',sum(r['candidate'] for r in subset),'fired',[(r['date'],round(r['target'],3)) for r in chosen],'ready mean',np.mean([r['target'] for r in eligible]),'fire mean',np.mean([r['target'] for r in chosen]) if chosen else None,flush=True)
    print('updates',rt.updates,'seconds',round(time.monotonic()-started),flush=True)
if __name__=='__main__':main()
