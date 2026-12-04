"""Offline checks for the user's explicit authorization after two Kimi timeouts."""
import copy
import importlib.util
import unittest
from pathlib import Path

s=importlib.util.spec_from_file_location('explicit_retry',Path(__file__).with_name('kimi_explicit_retry.py'))
k=importlib.util.module_from_spec(s)
if Path(s.origin).exists():s.loader.exec_module(k)


class ExplicitRetryTests(unittest.TestCase):
    def fixture(self):
        previous={'segment':'kimi-final-gap-v1','jobs':[
            {'id':f'SocialTC-0072--kimi--r{n}--renewed-gap','case_id':'SocialTC-0072',
             'alias':'kimi','intended_round':n,'body':{'model':'Pro/moonshotai/Kimi-K2.6',
             'messages':['synthetic frozen input'],'enable_thinking':False}}
            for n in (1,2)]}
        entries=[{'request_id':previous['jobs'][0]['id'],'status':'unknown',
                  'issues':['transport_failure']}]
        return previous,entries

    def test_exact_two_slots_preserve_inputs_and_all_three_old_exceptions(self):
        self.assertTrue(callable(getattr(k,'jobs',None)),'Explicitly authorized selector missing')
        m,entries=self.fixture();before=copy.deepcopy((m,entries))
        selected=k.jobs(m,entries)
        self.assertEqual((m,entries),before)
        self.assertEqual([(q['alias'],q['intended_round']) for q in selected],[('kimi',1),('kimi',2)])
        self.assertTrue(all(q['body']==m['jobs'][0]['body'] for q in selected))
        self.assertEqual(len({q['id'] for q in selected}),2)
        fingerprint=k.r.digest(selected[0]['body'])
        old=[{'request_id':rid,'status':'unknown','fingerprint':fingerprint}
             for rid in k.EXCEPTIONS]
        self.assertEqual(len(old),3)
        self.assertFalse(k.quarantined(old,selected[0]))
        for field,value in [('id','another-id'),('manual_gap_authorization','another-authorization'),
                            ('case_id','another-case'),('alias','qwen')]:
            wrong=copy.deepcopy(selected[0]);wrong[field]=value
            self.assertTrue(k.quarantined(old,wrong))
        unrelated=old+[{'request_id':'unrelated','status':'unknown','fingerprint':fingerprint}]
        self.assertTrue(k.quarantined(unrelated,selected[0]))
        new_unknown=old+[{'request_id':selected[0]['id'],'status':'unknown','fingerprint':fingerprint}]
        self.assertTrue(k.quarantined(new_unknown,selected[1]))

    def test_changed_inventory_or_body_stops_before_requests(self):
        self.assertTrue(callable(getattr(k,'jobs',None)),'Explicitly authorized selector missing')
        m,entries=self.fixture()
        selected=k.jobs(m,entries)
        with self.assertRaises(k.r.CheckFailure):
            k.jobs(m,entries+[{'request_id':selected[0]['id']}])
        with self.assertRaises(k.r.CheckFailure):
            k.jobs(m,entries+[{'request_id':m['jobs'][1]['id']}])
        for field,value in [('model','different-model'),('max_tokens',2048),('enable_thinking',True)]:
            wrong=copy.deepcopy(m);wrong['jobs'][0]['body'][field]=value
            with self.assertRaises(k.r.CheckFailure):k.jobs(wrong,entries)
        entries[0]['status']='returned'
        with self.assertRaises(k.r.CheckFailure):k.jobs(m,entries)


if __name__=='__main__':unittest.main()
