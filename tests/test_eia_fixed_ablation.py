import unittest
import numpy as np
from openmle_tta.eia_fixed_ablation import selection, EIAScore
from openmle_tta.online_ledger import ForecastLedger
from openmle_tta.evaluate_eia_original import original_metrics

class FixedAblationTest(unittest.TestCase):
    def setUp(self):
        issue=np.datetime64('2025-01-01','ns')+np.arange(100)*np.timedelta64(1,'D')
        p=np.ones((100,2,24));y=p.copy()
        self.ledger=ForecastLedger(p,y,issue,issue+np.timedelta64(1,'D'),dataset_id='eia930',model_id='chronos2',layout_id='x',frequency_seconds=3600,protocol='eia930',protocol_options={'availability_order':'strict_before'})
    def test_separation_and_strict_availability(self):
        cutoff=self.ledger.issue_times[90]
        train,feedback=selection(self.ledger,cutoff)
        self.assertEqual(len(train),56);self.assertEqual(len(feedback),7)
        self.assertEqual(train[-1],80);self.assertEqual(feedback[0],82);self.assertEqual(feedback[-1],88)
        self.assertTrue(np.all(self.ledger.label_available_at[train]<self.ledger.issue_times[feedback[0]]))
        self.assertTrue(np.all(self.ledger.label_available_at[feedback]<cutoff))
        self.assertFalse(set(train)&set(feedback))
    def test_scores_match_original(self):
        p=np.array([[[1.,2.],[4.,8.]],[[2.,3.],[4.,5.]]]);y=p+1;y[0,0,0]=np.nan
        mask=np.isfinite(y);std=np.array([2.,4.]);scale=np.array([3.,5.])
        expected=original_metrics(p,y,mask,std,scale);actual=EIAScore(std,scale).score(p,y,mask)
        for k,v in expected.items():self.assertEqual(actual[k],v)
        self.assertEqual(actual['mae'],expected['test_mae_raw'])
if __name__=='__main__':unittest.main()

class ReplayTest(unittest.TestCase):
    def test_scheduled_version_switches_and_issue_day_keeps_old_version(self):
        import json, sys, tempfile
        from pathlib import Path
        from unittest.mock import patch
        from openmle_tta import eia_fixed_ablation as a
        issue=a.START+np.arange(-70,335)*np.timedelta64(1,'D')
        pred=np.ones((len(issue),1,24),dtype=np.float32);target=pred.copy()
        ledger=ForecastLedger(pred,target,issue,issue+np.timedelta64(1,'D'),dataset_id='eia930',model_id='chronos2',layout_id='x',frequency_seconds=3600,protocol='eia930',protocol_options={'availability_order':'strict_before'})
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); source=root/'source';source.mkdir()
            for name,arr in [('targets.npy',target[70:]),('valid_mask.npy',np.isfinite(target[70:])),('issue_times.npy',issue[70:]),('label_available_at.npy',issue[70:]+np.timedelta64(1,'D'))]:np.save(source/name,arr)
            def search(path,cutoff,objective=None):
                path.mkdir();return 'adapter '+str(cutoff),{'elapsed_seconds':1}
            def apply(code,ledger,train,index,out):return np.full((1,24),float(len(code)))
            with patch.object(a,'load_inputs',return_value=(ledger,70,{},np.ones(1),np.ones(1))),patch.object(a,'TEST',source),patch.object(a,'sha',return_value='hash'),patch.object(a,'run_search',side_effect=search),patch.object(a,'invoke',side_effect=apply),patch.object(a.evo,'load_dotenv'),patch.object(a.evo,'imports_from_clean_source'),patch.dict('os.environ',{'DEEPSEEK_API_KEY':'test'}),patch.object(sys,'argv',['test','--execute','--output-dir',str(root/'out')]),patch('builtins.print'):
                # Runtime identity probe uses the same executor; return the identity there.
                with patch.object(a,'invoke',side_effect=lambda code,*args: np.ones((1,24)) if code==a.evo.BASELINE_CODE else apply(code,*args)):
                    a.main()
            versions=json.loads((root/'out/versions.json').read_text())
            self.assertEqual(versions[47],'chronos2')
            self.assertNotEqual(versions[48],'chronos2')
            self.assertEqual(versions[94],versions[95])
            self.assertNotEqual(versions[95],versions[96])
            self.assertEqual(len(json.loads((root/'out/daily_metrics.json').read_text())),335)

class DynamicDeploymentTest(unittest.TestCase):
    def test_latest_strictly_mature_data_and_search_feedback_can_be_reused(self):
        from openmle_tta.eia_fixed_ablation import deployment_training_indices
        issue=np.datetime64('2025-01-01','ns')+np.arange(120)*np.timedelta64(1,'D')
        p=np.ones((120,2,24));y=p.copy()
        ledger=ForecastLedger(p,y,issue,issue+np.timedelta64(1,'D'),dataset_id='eia930',model_id='chronos2',layout_id='x',frequency_seconds=3600,protocol='eia930',protocol_options={'availability_order':'strict_before'})
        first=deployment_training_indices(ledger,issue[90])
        second=deployment_training_indices(ledger,issue[91])
        self.assertEqual((first[0],first[-1]),(33,88))
        self.assertEqual((second[0],second[-1]),(34,89))
        self.assertTrue(np.all(ledger.label_available_at[first]<issue[90]))
        self.assertNotIn(89,first)  # becomes available exactly at issue
        _,feedback=selection(ledger,issue[89])
        self.assertTrue(set(feedback).issubset(first))
