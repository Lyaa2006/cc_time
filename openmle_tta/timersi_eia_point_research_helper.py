"""Public R-fold helper: exact pooled EIA nMAE/nMSE objective for agent EDA."""
import json
from pathlib import Path
import numpy as np
from timersi_u1.research_sdk import load_fold

def _errors(point,truth,scales):
 p=np.asarray(point,float);y=np.asarray(truth,float);s=np.asarray(scales,float)
 if p.shape!=y.shape or p.ndim!=3 or p.shape[2]!=1 or s.shape!=(p.shape[0],):raise ValueError('invalid arrays')
 if not np.isfinite(p).all() or not np.isfinite(s).all() or np.any(s<=0):raise ValueError('invalid prediction or scales')
 mask=np.isfinite(y);v=((p-y)/s[:,None,None])[mask]
 if not len(v):raise ValueError('no truth')
 return len(v),float(np.abs(v).sum()),float(np.square(v).sum())

def score_all(directory, forecasts):
 directory=Path(directory); index=json.loads((directory/'INDEX.json').read_text());scales=json.loads((directory/'POINT-SCALES.json').read_text()); totals=np.zeros(3);raw_totals=np.zeros(3)
 expected={r['offset'] for r in index['folds']}
 if set(forecasts)!=expected:raise ValueError(f'provide all offsets {sorted(expected)}')
 for offset in sorted(expected):
  view,raw,evidence=load_fold(directory,offset);sd=[scales[it['id']] for it in view.items];truth=evidence['arrays']['truth'];prediction=forecasts[offset]
  point=prediction.point if hasattr(prediction,'point') else prediction
  totals+=_errors(point,truth,sd);raw_totals+=_errors(raw.point,truth,sd)
 mae,mse=totals[1:]/totals[0];rmae,rmse=raw_totals[1:]/raw_totals[0]
 if rmae<=0 or rmse<=0:raise ValueError('invalid raw loss')
 return {'nMAE':mae,'nMSE':mse,'raw_nMAE':rmae,'raw_nMSE':rmse,'point_objective':.5*(mae/rmae+mse/rmse)}
