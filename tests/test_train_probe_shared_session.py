"""Verify shared feedback and Raw reset with cached forecasts and mocked agent."""
from argparse import Namespace
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import numpy as np
from timersi_u1.core import ProgramBank
from timersi_u1.memory import MaturedMemory
from timersi_u1.program import load_program
from timersi_u1.tools import Tools
from openmle_tta.train_probe_search import search

BASE=Path(__file__).resolve().parents[1]
SOURCE=BASE/'outputs/timersi_eia_7day_research_only_3probe_20261213/research'
PANEL=Path('/mnt/lyaa/time_series/data/derived/energybench_eia930_load_v1/panel.npz')

@unittest.skipUnless(PANEL.exists() and (SOURCE/'TASK.json').exists(),'local cache unavailable')
class SharedSessionTests(unittest.TestCase):
    def test_multiple_probes_freeze_feedback_and_reset_to_raw(self):
        import datasets, fev
        from timersi_u1 import interactive, isolation
        with TemporaryDirectory() as tmp:
            root=Path(tmp);datasets.config.HF_DATASETS_CACHE=root/'dataset-cache'
            from openmle_tta.eia_task_context import fev_task_descriptions
            conf=json.loads((SOURCE/'TASK.json').read_text());conf.update(eval_metric='MASE',extra_metrics=[], **fev_task_descriptions())
            task=fev.Task(**conf);task.load_full_dataset(num_proc=1)
            with np.load(PANEL,allow_pickle=False) as z:
                times=z['times'].astype('datetime64[ns]');x=z['causal_inputs'].astype(float)
                ids=json.loads(str(z['metadata'].item()))['channels']
            scales=np.maximum(x[:np.searchsorted(times,np.datetime64('2025-10-01','ns'))].std(axis=0),1e-6)
            checkpoint=json.loads((SOURCE/'RUN.json').read_text())['checkpoint']
            args=Namespace(task=task.task_name,backbone='timesfm25',max_items=64,research_windows=7,iterations=2,
                model='fable',effort='high',agent_timeout=900,vertex_project='',vertex_region='global',
                train_probe_instructions='Try different mechanisms.')
            def fake_session(folder,packet,history,parent,previous,public,budget,callback,*a,**kw):
                self.assertEqual(budget,2)
                self.assertEqual(packet['research_phase'],'train')
                self.assertEqual(packet['train_probe_instructions'],'Try different mechanisms.')
                workspace=Path(folder)/'workspace';(workspace/'program').mkdir(parents=True)
                for index in range(2):
                    (workspace/'program/candidate.py').write_text('def predict(view, tools, memory):\n    return tools.native(view)\n')
                    result=callback(workspace,index,{'parent':'raw'})
                    self.assertEqual(result['parent'],'raw');self.assertEqual(result['status'],'complete')
                    self.assertEqual(result['next_probe_instructions'],'Try different mechanisms.')
                    self.assertTrue((workspace/f'archive/probe-{index:03d}/code/candidate.py').exists())
                return {'probe_requests':2,'agent_error':None}
            def local(spec,view,tools,memory):return load_program(spec['code'],spec.get('files'))['predict'](view,tools,memory)
            tools=Tools(checkpoint,'cpu',root/'local',cache_only=True,native_cache=SOURCE/'native-cache')
            with patch.dict(os.environ,{'TIMERSI_EIA_72':'1','TIMERSI_EIA_BACKBONE':'timesfm25',
                                      'TIMERSI_EIA_POINT_OBJECTIVE':'1','TIMERSI_E185_ROOT':str(root)}), \
                 patch.object(interactive,'interactive_session',side_effect=fake_session), \
                 patch.object(isolation,'predict',side_effect=local):
                selected,result=search(args,root,task,task.get_window(0,num_proc=1),ProgramBank(),tools,
                    MaturedMemory(root/'memory'),[],[],dict(zip(ids,scales)))
            self.assertEqual(result['probe_requests'],2)
            self.assertIn('e000_candidate_000',result['point_scores'])
            self.assertIn('e000_candidate_001',result['point_scores'])
            self.assertEqual(json.loads((root/'iterations/e000-iter-001/PROBE-REQUEST.json').read_text())['parent'],'raw')
