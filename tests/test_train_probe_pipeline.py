import json
from types import SimpleNamespace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
import numpy as np
from openmle_tta.train_probe_pipeline import evaluation_indices
from openmle_tta import train_probe_cards

class TrainProbeTests(TestCase):
    def test_summary_accepts_natural_language(self):
        result = train_probe_cards.summarize_experience([], 'retrospective',
            chat=lambda *args, **kwargs: {'content':'Observed evidence'})
        self.assertEqual(result, 'Observed evidence')

    def test_future_windows_and_boundary(self):
        first = np.datetime64('2025-01-01', 'ns')
        origins = first + np.arange(70) * np.timedelta64(1, 'D')
        ledger = SimpleNamespace(issue_times=origins, label_available_at=origins + np.timedelta64(1, 'D'))
        np.testing.assert_array_equal(evaluation_indices(ledger, first, first + np.timedelta64(58, 'D')), np.arange(1, 57))
        with self.assertRaisesRegex(ValueError, 'mature'):
            evaluation_indices(ledger, first, first + np.timedelta64(57, 'D'))
        ledger.issue_times = np.delete(origins, 20)
        with self.assertRaisesRegex(ValueError, 'consecutive'):
            evaluation_indices(ledger, first)

    def test_card_links_actual_successful_candidate(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            probe = root/'session/research/iterations/e000-iter-002'
            (probe/'code').mkdir(parents=True)
            (probe/'code/candidate.py').write_text('"""A real pipeline."""\ndef predict(): pass\n')
            (probe/'HYPOTHESIS.md').write_text('A hypothesis')
            captured = {}
            def publish(**kwargs):
                captured.update(kwargs); captured['attachment'] = json.loads(kwargs['results_path'].read_text())
                return {'card_id':'card'}, True
            report = {'candidate':'e000_candidate_002', 'candidate_sha256':'hash', 'windows':{'28':{}, '56':{}},
                      'limitations':'retrospective', 'evidence_available_at_utc':'2025-01-01Z'}
            with patch.object(train_probe_cards, 'publish', publish):
                train_probe_cards.write_card(root, [report], root/'input.jsonl',
                    chat=lambda *args, **kwargs: {'content':'Observed evidence'})
            item = captured['attachment']['experiences'][0]
            self.assertEqual(item['hypothesis'], 'A hypothesis')
            self.assertEqual(item['pipeline_description'], 'A real pipeline.')
            self.assertEqual(item['pipeline_dir'], '../session/research/iterations/e000-iter-002/code')
            self.assertNotEqual(captured['board_path'], root/'input.jsonl')

    def test_single_session_scores_only_completed_candidates(self):
        from openmle_tta import train_probe_pipeline as pipeline
        with TemporaryDirectory() as directory:
            root=Path(directory); prompt=root/'prompt.txt';prompt.write_text('Try diverse branches.')
            commands=[]
            def profile(context, cutoff, out, trigger):
                return 'context', 'test-model', Path(out)/'profile.trace.json'
            def run(command, **kwargs):
                commands.append(command)
                if command[2]=='openmle_tta.train_probe_research':
                    r=Path(command[command.index('--output-dir')+1])/'research';r.mkdir(parents=True)
                    records={'e000_candidate_000':{},'e000_candidate_001':{},'e000_candidate_002':{}}
                    (r/'PROGRAM-BANK.json').write_text(json.dumps(records))
                    (r/'RESEARCH-RESULT.json').write_text(json.dumps({'point_scores':{'e000_candidate_000':0.9,'e000_candidate_002':0.8}}))
                    for i in range(3):
                        d=r/f'iterations/e000-iter-{i:03d}';d.mkdir(parents=True)
                        (d/'R-FEEDBACK.json').write_text(json.dumps({'status':'failed' if i==1 else 'complete',
                            'results':{f'e000_candidate_{i:03d}':{}}}))
                else:
                    target=Path(command[command.index('--output-dir')+1]);target.mkdir(parents=True)
                    candidate=command[command.index('--candidate')+1]
                    (target/'report.json').write_text(json.dumps({'candidate':candidate}))
                return SimpleNamespace(returncode=0)
            with patch.object(pipeline,'load_train_ledger',return_value=(object(),{'checkpoint':'ckpt','checkpoint_provenance':'test'})), \
                 patch.object(pipeline,'evaluation_indices'), patch('openmle_tta.evo_adapter.load_dotenv'), \
                 patch('openmle_tta.template_experience_cards.event_context', return_value={}), \
                 patch('openmle_tta.eia_train_trigger_profiles.generate_profile',side_effect=profile), \
                 patch.object(pipeline.subprocess,'run',side_effect=run), \
                 patch('openmle_tta.train_probe_cards.write_card') as card:
                out=root/'out';pipeline.main(['--cutoff','2020-01-01','--prompt',str(prompt),
                    '--experience-board',str(root/'board'),'--output-dir',str(out),'--probes','6'])
            self.assertEqual(sum(c[2]=='openmle_tta.train_probe_research' for c in commands),1)
            self.assertEqual(commands[0][commands[0].index('--probes')+1],'6')
            self.assertEqual([c[c.index('--candidate')+1] for c in commands[1:]],['e000_candidate_000','e000_candidate_002'])
            self.assertEqual(len(card.call_args.args[1]),2)

class TimeoutRecoveryTests(TestCase):
    def test_timeout_recovers_only_unsubmitted_valid_draft(self):
        from openmle_tta.train_probe_search import recover_timed_out_session
        with TemporaryDirectory() as directory:
            root=Path(directory);(root/'AGENT-RESULT.json').write_text('{"timeout":true}')
            (root/'workspace/program').mkdir(parents=True)
            (root/'workspace/program/candidate.py').write_text('def predict(): pass')
            calls=[]
            def register(workspace,index,request):
                calls.append((workspace,index,request));return {'status':'complete'}
            session={'agent_error':'timeout','probe_requests':0}
            result=recover_timed_out_session(session,root,[],register)
            self.assertIsNone(result['agent_error'])
            self.assertEqual(result['timeout_recovery']['status'],'draft_evaluated')
            self.assertEqual(calls[0][1:],(0,{'parent':'raw'}))
            calls.clear()
            kept=recover_timed_out_session({'agent_error':'timeout','probe_requests':1},root,[{'status':'complete'}],register)
            self.assertEqual(kept['timeout_recovery']['status'],'retained_submitted_probe')
            self.assertFalse(calls)
            failed=recover_timed_out_session(session,root,[],lambda *a:{'status':'failed'})
            self.assertEqual(failed['agent_error'],'timeout')
            (root/'AGENT-RESULT.json').write_text('{"timeout":false}')
            self.assertEqual(recover_timed_out_session(session,root,[],register),session)
