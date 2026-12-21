"""Exact CPU scoring and typed R fixtures for agent-side numerical analysis."""
import json
import tempfile
from pathlib import Path
import numpy as np
from .core import Forecast
from .data import View


def load_fold(directory, offset):
    directory=Path(directory)
    index=json.loads((directory/'INDEX.json').read_text())
    spec=next(row for row in index['folds'] if row['offset']==offset)
    with np.load(directory/spec['arrays'],allow_pickle=False) as arrays:
        data={key:arrays[key].copy() for key in arrays.files}
    items=[]
    for row in spec['items']:
        item={'id':row['id'],'static':row['static'],'y':data[row['y']],
              'timestamps':data[row['timestamps']].astype('datetime64[ns]')}
        if 'observed' in row:item['observed']=data[row['observed']].astype(bool)
        for kind in ('known','past','known_raw','past_raw'):
            item[kind]={name:data[key] for name,key in row[kind].items()}
        items.append(item)
    view=View(items,spec['horizon'],spec['seasonality'],spec['targets'],spec['frequency'],spec['facts'])
    raw=Forecast(data['raw_point'],data['raw_quantiles'])
    return view,raw,{'spec':spec,'arrays':data}


def score_forecast(forecast, evidence):
    """Same FEV metric classes, scaling histories, masks and epsilon as executor."""
    import fev.metrics
    spec=evidence['spec'];data=evidence['arrays']
    forecast.validate()
    kwargs={'y_true':data['truth'],'y_pred':forecast.point,'q_pred':forecast.quantiles,
            'y_past':data['metric_y_past'],'y_past_lengths':data['metric_y_past_lengths'],
            'seasonality':spec['seasonality'],'quantile_levels':spec['quantile_levels']}
    return {row['name']:float(np.nanmean(getattr(fev.metrics,row['name'])(**row['kwargs']).compute(**kwargs)))
            for row in spec['metrics']}


class CachedRaw:
    """Only an unchanged Raw call is available in this CPU-only fixture."""
    def __init__(self,view,raw,output=None):
        self.view,self.raw=view,raw
        self.output=output

    def cached_array(self, operation, inputs, compute):
        from .numerical_cache import cached_array
        return cached_array(self,operation,inputs,compute)

    def timesfm(self,view,**kwargs):
        if view is not self.view or kwargs:
            raise ValueError('Only the original Raw view is cached; native variants require executor evaluation')
        return Forecast(self.raw.point.copy(),self.raw.quantiles.copy())

    def native(self,view,**kwargs):
        return self.timesfm(view,**kwargs)

    def chronos2(self,view,**kwargs):
        import os
        if os.environ.get('TIMERSI_EIA_BACKBONE') != 'chronos2':
            raise ValueError('Chronos-2 is not the configured EIA backbone')
        return self.timesfm(view,**kwargs)

    def shift(self,forecast,delta):
        from .tools import Tools
        return Tools.shift(self,forecast,delta)

    def spread(self,forecast,factor=1.):
        from .tools import Tools
        return Tools.spread(self,forecast,factor)

    def blend(self,predictions,weights):
        from .core import blend
        return blend(predictions,weights)


def load_native_tools(directory, output):
    """Replay exact, previously evaluated R inputs without loading a foundation model."""
    from .tools import Tools
    directory = Path(directory)
    index = json.loads((directory/'INDEX.json').read_text())
    return Tools(index['checkpoint'], 'cpu', output, cache_only=True, native_cache=directory)


def load_mature_history(directory, view):
    """Load published raw history strictly mature before this research origin."""
    directory = Path(directory)
    metadata = directory/'history.json'
    if not metadata.exists():
        return None
    times = [np.datetime64(item['timestamps'][item['y'].shape[1]], 'ns') for item in view.items]
    if not times or any(np.isnat(t) or t != times[0] for t in times):
        raise ValueError('expected a common research origin')
    rows = []
    policy = directory/'history_policy.json'
    max_days = json.loads(policy.read_text()).get('max_history_days') if policy.exists() else None
    if max_days is not None and (type(max_days) is not int or max_days < 1):
        raise ValueError('invalid history policy')
    with np.load(directory/'history.npz', allow_pickle=False) as arrays:
        loaded_arrays = {key: arrays[key] for key in arrays.files}
        for row in json.loads(metadata.read_text()):
            issue = np.datetime64(row['starts'][0], 'ns')
            maturity = np.datetime64(row['label_available_at'], 'ns')
            if np.isnat(issue) or np.isnat(maturity):
                raise ValueError('history has an invalid timestamp')
            if issue < times[0] and maturity < times[0] and (max_days is None or issue >= times[0] - np.timedelta64(max_days, 'D')):
                item = {k: loaded_arrays[v['array']][v['index']].copy()
                        if isinstance(v, dict) and set(v) == {'array', 'index'} else v
                        for k, v in row.items()}
                ids = [str(it['id']) for it in view.items]
                source_ids = list(map(str, item['ids']))
                if len(set(ids)) != len(ids) or set(ids) != set(source_ids):
                    raise ValueError('research fold channels do not match published history')
                order = [source_ids.index(name) for name in ids]
                for key in ('ids', 'starts', 'ends'):
                    item[key] = [item[key][i] for i in order]
                for key in ('point', 'truth'):
                    item[key] = item[key][order]
                if 'context' in item:
                    item['context'] = item['context'][:, order]
                rows.append(item)
    return rows


def run_local(directory, offset, program_directory, output=None, native_directory=None, memory=None):
    """Run a CPU program with Raw or an exact per-fold native archive, never GPU."""
    from .program import load_program
    from .core import write
    directory=Path(directory);program_directory=Path(program_directory)
    view,raw,evidence=load_fold(directory,offset)
    if memory is None:
        memory = load_mature_history(directory, view) or []
    files={str(p.relative_to(program_directory)):p.read_text()
           for p in program_directory.rglob('*.py') if '__pycache__' not in p.parts}
    program=load_program(files['candidate.py'],files)
    with tempfile.TemporaryDirectory(prefix='timersi-r-replay-') as scratch:
        tools = CachedRaw(view,raw,scratch) if native_directory is None else load_native_tools(native_directory,scratch)
        forecast=program['predict'](view,tools,list(memory))
    metrics=score_forecast(forecast,evidence)
    if output is not None:
        output=Path(output);output.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(output/'predictions.npz',point=forecast.point,quantiles=forecast.quantiles)
        write(output/'METRICS.json',metrics)
    return forecast,metrics


def run_local_sequence(directory, program_directory, native_directories=None):
    """Replay all public folds in time order with per-origin history and state."""
    from .program import load_program
    directory, program_directory = Path(directory), Path(program_directory)
    if not (directory/'history.json').exists():
        raise ValueError('online replay requires published mature history')
    index = json.loads((directory/'INDEX.json').read_text())
    folds = []
    for row in index['folds']:
        view, raw, evidence = load_fold(directory, row['offset'])
        origins = [np.datetime64(it['timestamps'][it['y'].shape[1]], 'ns') for it in view.items]
        if not origins or any(np.isnat(t) or t != origins[0] for t in origins):
            raise ValueError('expected a common research origin')
        folds.append((origins[0], row['offset'], view, raw, evidence))
    folds.sort(key=lambda x: x[0])
    if any(folds[i][0] <= folds[i-1][0] for i in range(1, len(folds))):
        raise ValueError('research origins must be unique and ordered')
    files = {str(p.relative_to(program_directory)): p.read_text()
             for p in program_directory.rglob('*.py') if '__pycache__' not in p.parts}
    state, forecasts = None, {}
    native_directories = native_directories or {}
    for _, offset, view, raw, _ in folds:
        memory = load_mature_history(directory, view)
        program = load_program(files['candidate.py'], files)
        with tempfile.TemporaryDirectory(prefix='timersi-r-replay-') as scratch:
            native_dir = native_directories.get(offset)
            tools = CachedRaw(view, raw, scratch) if native_dir is None else load_native_tools(native_dir, scratch)
            if callable(program.get('predict_online')):
                forecast, state = program['predict_online'](view, tools, memory, state)
                encoded = json.dumps(state, allow_nan=False, separators=(',', ':'))
                if len(encoded.encode('utf-8')) > 10_000_000:
                    raise ValueError('online state exceeds 10 MB')
                state = json.loads(encoded)
            else:
                forecast = program['predict'](view, tools, memory)
            forecasts[offset] = forecast.validate()
    return forecasts
