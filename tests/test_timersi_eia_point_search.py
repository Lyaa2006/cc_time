"""Point research uses the same objective and feedback for both EIA backbones."""
from argparse import Namespace
from contextlib import contextmanager
import json
import os
from pathlib import Path
import tempfile
import unittest
import sys
from unittest.mock import patch

import numpy as np

from timersi_u1 import eia_point_prompt
from timersi_u1.core import ProgramBank
from timersi_u1.memory import MaturedMemory
from timersi_u1.program import load_program
from timersi_u1.research_sdk import load_fold
from timersi_u1.tools import Tools
from openmle_tta.timersi_eia_point_research_helper import score_all
from openmle_tta.timersi_eia_point_search import search

BASE = Path(__file__).resolve().parents[1]
PANEL = Path('/mnt/lyaa/time_series/data/derived/energybench_eia930_load_v1/panel.npz')
RUNS = {
    'timesfm25': BASE/'outputs/timersi_eia_7day_research_only_3probe_20261213/research',
    'chronos2': BASE/'outputs/timersi_eia_chronos2_1128_3probe_20261214/research',
}


class PointPromptTest(unittest.TestCase):
    def test_train_and_test_use_separate_research_guides(self):
        from timersi_u1 import agent, isolation
        @contextmanager
        def fake_launch(command, *args, **kwargs):
            yield command
        class Process:
            pid = 12345
            def __init__(self, command, *args, stdout=None, **kwargs):
                self.command = command
                Process.last_command = command
                stdout.write(json.dumps({'type':'assistant','message':{'model':'fake','content':[]}})+'\n')
                stdout.flush()
            def wait(self, timeout=None): return 0
        env = {'TIMERSI_EIA_72':'1', 'TIMERSI_EIA_BACKBONE':'timesfm25',
               'TIMERSI_EIA_POINT_OBJECTIVE':'1', 'TIMERSI_EIA_RUNTIME':str(BASE/'.timersi-env'),
               'TIMERSI_EIA_HIDE_METHOD_LIBRARY':'1', 'CLAUDE_CODE_BINARY':'/bin/true'}
        with patch.dict(os.environ, env), patch.object(isolation, 'agent_launch', fake_launch), \
             patch.object(agent.subprocess, 'Popen', Process), \
             patch.object(agent, 'vertex_session_route', return_value=([], {}, {})), \
             patch.object(agent, 'observed_vertex_routes', return_value=[]):
            for phase in ('train', 'test'):
                with self.subTest(phase=phase), tempfile.TemporaryDirectory() as tmp:
                    folder = Path(tmp)/'agent-session'; workspace = folder/'workspace'
                    (workspace/'.git').mkdir(parents=True)
                    (workspace/'program').mkdir()
                    (workspace/'program/candidate.py').write_text('def predict(view, tools, memory):\n    return tools.native(view)\n')
                    packet = {'research_design':'old-style', 'context_comparison':{}}
                    packet['research_phase'] = phase
                    stage = (BASE / 'prompts' / (phase + '_probe_control.txt')).read_text().strip()
                    packet[phase + '_probe_instructions'] = stage
                    agent.propose(folder, packet, [], '', [], model='fake', publish_session_history=False)
                    request = (folder/'REQUEST.md').read_text()
                    self.assertEqual(Process.last_command[-1], request)
                    supplied = json.loads((workspace/'INPUT.json').read_text())
                    self.assertEqual(supplied[phase + '_probe_instructions'], stage)
                    self.assertNotIn(stage, request)
                    self.assertIn('phase instructions in INPUT.json', request)
                    self.assertNotIn(('test' if phase == 'train' else 'train') + '_probe_instructions', supplied)

    def test_common_prompt_has_only_point_objective_and_allows_raw(self):
        for backbone in ('timesfm25','chronos2'):
            text=eia_point_prompt.GUIDE+'\n'+eia_point_prompt.API+'\n'+eia_point_prompt.backbone_notice(backbone)
            self.assertNotIn('SQL',text.upper())
            self.assertNotIn('centre error',text.lower())
            self.assertIn('point_objective',text)
            self.assertIn('nMAE',text)
            self.assertIn('nMSE',text)
            self.assertIn('always eligible to win',text)

    def test_actual_old_style_session_materials_use_point_instructions(self):
        from timersi_u1 import agent, isolation
        for backbone in ('timesfm25', 'chronos2'):
          for hidden in (False, True):
            with self.subTest(backbone=backbone,hidden=hidden), tempfile.TemporaryDirectory() as tmp:
                folder=Path(tmp)/'agent-session';workspace=folder/'workspace'
                (workspace/'.git').mkdir(parents=True)
                (workspace/'program').mkdir()
                (workspace/'program'/'candidate.py').write_text('def predict(view, tools, memory):\n    return tools.native(view)\n')
                @contextmanager
                def fake_launch(command,*args,**kwargs):
                    yield command
                class Process:
                    pid=12345
                    def __init__(self,*args,stdout=None,**kwargs):
                        stdout.write(json.dumps({'type':'assistant','message':{'model':'fake-model','content':[]}})+'\n')
                        stdout.flush()
                    def wait(self,timeout=None):return 0
                history=[{'epoch':0,'iteration':0,'parent':'raw','status':'complete',
                    'research_incumbent':'raw','incumbent_objective':1.0,
                    'results':{'example':{'point_objective':1.0,'nMAE':2.0,'nMSE':3.0,'folds':[]}}}]
                env={'TIMERSI_EIA_72':'1','TIMERSI_EIA_BACKBONE':backbone,
                     'TIMERSI_EIA_POINT_OBJECTIVE':'1','TIMERSI_EIA_RUNTIME':str(BASE/'.timersi-env'),
                     'TIMERSI_EIA_FULL_HISTORY':'1',
                     'TIMERSI_EIA_HIDE_METHOD_LIBRARY':'1' if hidden else '0',
                     'CLAUDE_CODE_BINARY':'/bin/true'}
                with patch.dict(os.environ,env), patch.object(isolation,'agent_launch',fake_launch), \
                     patch.object(agent.subprocess,'Popen',Process), \
                     patch.object(agent,'vertex_session_route',return_value=([],{},{})), \
                     patch.object(agent,'observed_vertex_routes',return_value=[]):
                    agent.propose(folder,{'research_design':'old-style','context_comparison':{}},
                        history,'',[],model='fake',publish_session_history=False)
                paths=[folder/'REQUEST.md',workspace/'API.md',workspace/'history.json']
                if hidden:
                    self.assertFalse((workspace/'program/method_library').exists())
                    self.assertEqual(json.loads((workspace/'INPUT.json').read_text())['editable_method_references'],[])
                    self.assertNotIn('method_library',(folder/'REQUEST.md').read_text())
                else:
                    paths.append(workspace/'program/method_library/README.md')
                    self.assertTrue(json.loads((workspace/'INPUT.json').read_text())['editable_method_references'])
                for path in paths:
                    self.assertNotIn('SQL',path.read_text().upper(),str(path))
                self.assertIn('point_objective',(workspace/'history.json').read_text())
                request=(folder/'REQUEST.md').read_text()
                api=(workspace/'API.md').read_text()
                self.assertIn('Completed probes, code and feedback',request)
                self.assertNotIn('copy any reusable code into program/',request)
                self.assertNotIn('--parent raw',request)
                self.assertIn('repeatedly run after publication',request)
                self.assertNotIn('Causal history and online state',request)
                self.assertNotIn('72',request)
                self.assertNotIn('point_objective',request)
                self.assertIn('point_objective',api)
                self.assertIn('predict_online(view, tools, memory, state)',api)
                self.assertIn('strictly matured raw baseline',api)
                self.assertIn('watermark',api)
                self.assertIn('Chronos-2' if backbone == 'chronos2' else 'TimesFM 2.5',api)
                self.assertNotIn('INITIAL_HISTORY_ORIGINS',request)
                self.assertNotIn('template adaptation',request.lower())
                self.assertNotIn('without searching over mechanism alternatives',request)

    def test_api_matches_legacy_history_and_external_research(self):
        legacy=eia_point_prompt.point_api('timesfm25', False)
        self.assertIn('does not supply persistent online state',legacy)
        self.assertNotIn('strictly matured raw baseline',legacy)
        self.assertIn('External data services are not available',legacy)
        full=eia_point_prompt.point_api('chronos2', True, True)
        self.assertIn('External data services:',full)
        self.assertIn('Only research can access',full)
        self.assertIn('All EIA channels',full)
        usable=eia_point_prompt.point_api('timesfm25', True, True, True)
        self.assertIn('incorporated into candidate pipelines',usable)
        self.assertNotIn('ba=PJM',usable)
        self.assertNotIn('2025-11-28',usable)
        self.assertIn('from point_objective import score_all',usable)

    def test_phase1_switch_dispatches_options(self):
        from openmle_tta import run_timersi_eia_first, run_timersi_eia_point_phase1
        argv=['run', '--output-dir', '/tmp/test-run', '--phase1-only', '--backbone', 'chronos2']
        with patch.object(sys, 'argv', argv), patch.object(run_timersi_eia_point_phase1, 'main') as phase1:
            run_timersi_eia_first.main()
        phase1.assert_called_once_with(['--output-dir', '/tmp/test-run', '--backbone', 'chronos2'])

    def test_test_adaptation_history_does_not_inject_train_library(self):
        from openmle_tta.run_timersi_eia_point_phase1 import configure_history_environment
        for legacy in (False, True):
            with self.subTest(legacy=legacy), patch.dict(os.environ, {
                'TIMERSI_MY_METHOD_LIB': '/train/only', 'TIMERSI_EIA_FULL_HISTORY': '1'}):
                configure_history_environment(legacy)
                self.assertNotIn('TIMERSI_MY_METHOD_LIB', os.environ)
                self.assertEqual(os.environ.get('TIMERSI_EIA_FULL_HISTORY'), None if legacy else '1')


@unittest.skipUnless(PANEL.exists() and all((p/'TASK.json').exists() for p in RUNS.values()),'local EIA caches unavailable')
class PointSearchIntegrationTest(unittest.TestCase):
    def test_both_backbones_use_same_real_cache_and_point_feedback(self):
        import datasets
        import fev
        from timersi_u1 import interactive, isolation
        with np.load(PANEL,allow_pickle=False) as z:
            times=z['times'].astype('datetime64[ns]');x=z['causal_inputs'].astype(float)
            names=json.loads(str(z['metadata'].item()))['channels']
        scales=np.maximum(x[:np.searchsorted(times,np.datetime64('2025-10-01','ns'))].std(axis=0),1e-6)
        scale_by_id=dict(zip(names,scales.tolist()))
        for backbone,source in RUNS.items():
            with self.subTest(backbone=backbone),tempfile.TemporaryDirectory() as tmp:
                root=Path(tmp);datasets.config.HF_DATASETS_CACHE=root/'dataset-cache'
                task_config=json.loads((source/'TASK.json').read_text())
                from openmle_tta.eia_task_context import fev_task_descriptions
                task_config.update(eval_metric='MASE',extra_metrics=[], **fev_task_descriptions())
                task=fev.Task(**task_config)
                task.load_full_dataset(num_proc=1)
                checkpoint=json.loads((source/'RUN.json').read_text())['checkpoint']
                tools=Tools(checkpoint,'cpu',root/'local',cache_only=True,native_cache=source/'native-cache')
                captured=[]
                def fake_session(folder,packet,history,parent_code,previous,research_directory,budget,callback,*args,**kwargs):
                    self.assertEqual(budget,3)
                    self.assertEqual(packet['task_facts']['description'], fev_task_descriptions()['task_description'])
                    self.assertEqual(packet['task_facts']['column_descriptions'], fev_task_descriptions()['column_descriptions'])
                    self.assertIn('point_objective',packet['raw_research'])
                    self.assertEqual(packet['trigger_profile'], 'Historical weather context')
                    self.assertEqual(packet['experience_retrieval']['status'], 'no_eligible_cards')
                    workspace=Path(folder)/'workspace';program=workspace/'program';program.mkdir(parents=True)
                    (program/'candidate.py').write_text('def predict(view, tools, memory):\n    return tools.native(view)\n')
                    captured.append(callback(workspace,0,{}))
                    archive=workspace/'archive/probe-000'
                    self.assertTrue((archive/'code/candidate.py').is_file())
                    self.assertTrue((archive/'R-FEEDBACK.json').is_file())
                    self.assertTrue((archive/'R-predictions/fold-7/e000_candidate_000/predictions.npz').is_file())
                    channels=captured[-1]['results']['e000_candidate_000']['per_channel']
                    self.assertEqual(set(channels),set(names))
                    self.assertTrue(all(v['count']==7*24 for v in channels.values()))
                    self.assertNotIn('SQL',json.dumps(captured[-1]).upper())
                    (program/'candidate.py').write_text('def predict(view, tools, memory):\n    return tools.shift(tools.native(view), 100.0)\n')
                    captured.append(callback(workspace,1,{'parent':'raw'}))
                    self.assertNotIn('SQL',json.dumps(captured[-1]).upper())
                    return {'probe_requests':2,'agent_error':None}
                def local_candidate(spec,view,tools,memory):
                    return load_program(spec['code'],spec.get('files'))['predict'](view,tools,memory)
                args=Namespace(task=task.task_name,backbone=backbone,max_items=64,research_windows=7,
                    iterations=3,model='fable',effort='high',agent_timeout=900,vertex_project='',vertex_region='global')
                args.trigger_experience={'profile':'Historical weather context',
                    'retrieval':{'status':'no_eligible_cards','selected':[]}}
                with patch.dict(os.environ,{'TIMERSI_EIA_72':'1','TIMERSI_EIA_BACKBONE':backbone,
                                           'TIMERSI_EIA_POINT_OBJECTIVE':'1','TIMERSI_E185_ROOT':str(root)}), \
                     patch.object(interactive,'interactive_session',side_effect=fake_session), \
                     patch.object(isolation,'predict',side_effect=local_candidate):
                    selected,result=search(args,root,task,task.get_window(0,num_proc=1),ProgramBank(),tools,
                                           MaturedMemory(root/'memory'),[],[],scale_by_id)
                self.assertEqual(selected,'raw')
                self.assertAlmostEqual(result['point_scores']['raw'],1.0,places=12)
                self.assertAlmostEqual(result['point_scores']['e000_candidate_000'],1.0,places=12)
                self.assertAlmostEqual(captured[0]['results']['e000_candidate_000']['point_objective'],1.0,places=12)
                self.assertGreater(result['point_scores']['e000_candidate_001'],1.0)
                public=root/'epochs/e000/public-research';idx=json.loads((public/'INDEX.json').read_text())
                forecasts={row['offset']:load_fold(public,row['offset'])[1] for row in idx['folds']}
                local=score_all(public,forecasts)
                self.assertAlmostEqual(local['point_objective'],1.0,places=12)
                self.assertAlmostEqual(local['nMAE'],result['raw_research']['nMAE'],places=12)
                self.assertAlmostEqual(local['nMSE'],result['raw_research']['nMSE'],places=12)
                prior={'timesfm25':(0.22573339336308942,0.12187650578598135),
                       'chronos2':(0.2050833262360204,0.08569527873899611)}
                self.assertAlmostEqual(local['nMAE'],prior[backbone][0],places=10)
                self.assertAlmostEqual(local['nMSE'],prior[backbone][1],places=10)
                candidate={}
                for row in idx['folds']:
                    offset=row['offset']
                    with np.load(root/'epochs/e000/judge'/f'fold-{offset}'/'e000_candidate_001'/'predictions.npz') as saved:
                        candidate[offset]=saved['point'].copy()
                expected=score_all(public,candidate)
                actual=captured[1]['results']['e000_candidate_001']
                self.assertAlmostEqual(expected['point_objective'],actual['point_objective'],places=12)
                self.assertAlmostEqual(expected['nMAE'],actual['nMAE'],places=12)
                self.assertAlmostEqual(expected['nMSE'],actual['nMSE'],places=12)
                self.assertEqual(idx['folds'][0]['metrics'],[])
                self.assertNotIn('SQL',json.dumps(result).upper())
                self.assertEqual(result['selection_offsets'],[])

if __name__=='__main__':unittest.main()
