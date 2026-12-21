"""Research context comparison and explicit executable/analysis separation."""
from pathlib import Path
import shutil
import numpy as np


def summarize(view):
    lengths = [it['y'].shape[1] for it in view.items]
    dates = [np.asarray(it['timestamps']).astype('datetime64[D]') for it in view.items]
    past_dates = [d[:n] for d,n in zip(dates,lengths)]
    future_dates = [d[n:] for d,n in zip(dates,lengths)]
    return {'entities':len(view.items), 'targets':len(view.targets),
        'frequency':view.frequency, 'horizon':view.horizon,
        'history_length':{'min':min(lengths),'median':float(np.median(lengths)),'max':max(lengths)},
        'past_start':str(min(d[0] for d in past_dates)),
        'past_end':str(max(d[-1] for d in past_dates)),
        'past_months':sorted({int(str(t)[5:7]) for d in past_dates for t in d}),
        'future_start':str(min(d[0] for d in future_dates)),
        'future_end':str(max(d[-1] for d in future_dates)),
        'known_columns':sorted({n for it in view.items for n in it['known']})}


def context_comparison(research_views, current):
    return {'research':{str(k):summarize(v) for k,v in research_views.items()},
        'current':summarize(current),
        'scope':'Visible inputs only; no selection labels or current future targets'}


def executable_root(workspace):
    workspace=Path(workspace)
    return workspace/'program' if (workspace/'program/candidate.py').exists() else workspace


def archive_analysis(workspace, destination):
    workspace=Path(workspace);destination=Path(destination)
    for name in ('eda','notes'):
        if (workspace/name).is_dir():
            shutil.copytree(workspace/name,destination/name,dirs_exist_ok=True,
                ignore=shutil.ignore_patterns('__pycache__'))
    for name in ('HYPOTHESIS.md','REFLECTION.md','CONTEXT-COMPARISON.json'):
        if (workspace/name).exists():
            destination.mkdir(parents=True,exist_ok=True)
            shutil.copy2(workspace/name,destination/name)
