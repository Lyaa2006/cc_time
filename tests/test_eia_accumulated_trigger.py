import unittest
import numpy as np
from trigger_fase.eia_accumulated_trigger import simulate, select_accumulated

class AccumulatedTriggerTests(unittest.TestCase):
    def rows(self,n=80):
        dates=np.datetime64('2024-09-20')+np.arange(n)*np.timedelta64(1,'D')
        return [{'date':str(d),'status':'ready','confirmed_score':1.,
                 'flags':{str(q):i in (3,6,7,8,31,32,33,65,66) for q in (90,95,97,99)}} for i,d in enumerate(dates)]
    def test_minimum_count_cooldown_and_causality(self):
        rows=self.rows();output=simulate(rows,95,2,cooldown=28)
        hits=[r['date'] for r in output if r['single_fire']]
        self.assertEqual(hits[0],rows[6]['date'])
        self.assertTrue(all(np.datetime64(b)-np.datetime64(a)>=np.timedelta64(28,'D') for a,b in zip(hits,hits[1:])))
        prefix=simulate(rows[:50],95,2,cooldown=28)
        self.assertEqual(output[:50],prefix)
    def test_warmup_or_gap_cannot_count_as_negative_ready_day(self):
        rows=self.rows(14);rows[3]['status']='model_warmup'
        result=simulate(rows,90,1,cooldown=28)
        self.assertFalse(any(r['single_fire'] for r in result[:10]))
        self.assertTrue(result[10]['both_ready'])
    def test_budget_is_limited_per_segment(self):
        rows=self.rows(160)
        for r in rows:r['flags']={str(q):True for q in (90,95,97,99)}
        result=simulate(rows,90,1,cooldown=1,limit=5)
        val=[r for r in result if '2024-10-01'<=r['date']<'2025-10-01' and r['single_fire']]
        self.assertEqual(len(val),5)

    def test_never_selects_silent_rule_when_none_hit(self):
        def entry(hit,requests,window=7):
            return {'config':{'window':window},'validation':{'current_events_hit':hit,
                'requests':requests,'current_mean_delay_days':0 if hit else None}}
        self.assertIsNone(select_accumulated({'silent':entry(0,[]),'active':entry(0,['x'])}))
        self.assertEqual(select_accumulated({'silent':entry(0,[]),'active':entry(1,['x'])}),'active')
if __name__=='__main__':unittest.main()
