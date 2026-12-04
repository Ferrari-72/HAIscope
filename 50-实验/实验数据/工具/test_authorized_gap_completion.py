"""Synthetic gap selection and immutable-history checks; no real API calls."""
import copy
import importlib.util
import unittest
from pathlib import Path

s=importlib.util.spec_from_file_location('gaps',Path(__file__).with_name('authorized_gap_completion.py'))
g=importlib.util.module_from_spec(s)
if Path(s.origin).exists():s.loader.exec_module(g)


class GapTests(unittest.TestCase):
    def fixture(self):
        source={};entries=[]
        for cid,alias,status in [('ToxiCN-train-1106','qwen','unknown'),
                                 ('SocialTC-1345','deepseek','submitted'),
                                 ('SocialTC-0072','kimi','returned')]:
            for n in (1,2):
                rid=f'{cid}--{alias}--r{n}'
                source[rid]=({'id':rid,'case_id':cid,'alias':alias,'round':n,'phase':'remaining',
                              'body':{'model':alias,'messages':[cid],'max_tokens':2048}},Path('.'))
            n=2 if alias=='deepseek' else 1
            q=source[f'{cid}--{alias}--r{n}'][0]
            entries.append({'request_id':q['id'],'status':status,'usage_valid':alias=='kimi',
                            'issues':['truncation','invalid_json'] if alias=='kimi' else [],
                            'fingerprint':'old','reserve_cny':'3','cost_cny':None})
        return source,entries

    def test_five_missing_slots_preserve_unknown_and_transmit_no_client_cap(self):
        self.assertTrue(callable(getattr(g,'jobs',None)),'Explicit gap selector is missing')
        source,entries=self.fixture();before=copy.deepcopy((source,entries))
        with self.assertRaises(g.r.CheckFailure):g.jobs(source,entries,authorization='继续')
        jobs=g.jobs(source,entries,authorization='补上缺口')
        self.assertEqual([(q['alias'],q['intended_round']) for q in jobs],
                         [('qwen',1),('qwen',2),('deepseek',2),('kimi',1),('kimi',2)])
        self.assertTrue(all('max_tokens' not in q['body'] for q in jobs))
        self.assertEqual(jobs[0]['historical_attempt'],'ToxiCN-train-1106--qwen--r1')
        self.assertIsNone(jobs[1]['historical_attempt'])
        self.assertEqual(jobs[2]['historical_attempt'],'SocialTC-1345--deepseek--r2')
        self.assertEqual((source,entries),before)
        self.assertEqual(len({q['id'] for q in jobs}),5)

    def test_new_attempt_or_recovered_answer_blocks_stale_gap_plan(self):
        self.assertTrue(callable(getattr(g,'jobs',None)),'Explicit gap selector is missing')
        source,entries=self.fixture()
        entries[0].update(status='returned',usage_valid=True,issues=[])
        with self.assertRaises(g.r.CheckFailure):g.jobs(source,entries)
        source,entries=self.fixture()
        entries.append({'request_id':'SocialTC-0072--kimi--r2','status':'unknown'})
        with self.assertRaises(g.r.CheckFailure):g.jobs(source,entries)

    def test_exception_is_exact_and_new_unknown_is_never_ignored(self):
        source,entries=self.fixture()
        q=g.jobs(source,entries)[0]
        entries[0]['fingerprint']=g.r.digest(q['body'])
        self.assertFalse(g.permitted_quarantine(entries,q))
        wrong=copy.deepcopy(q);wrong['id']='unrelated'
        self.assertTrue(g.permitted_quarantine(entries,wrong))
        entries.append(dict(entries[0],request_id=q['id']))
        self.assertTrue(g.permitted_quarantine(entries,q))


if __name__=='__main__':unittest.main()
