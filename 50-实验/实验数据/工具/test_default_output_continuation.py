"""Offline checks for the explicitly authorized output-policy continuation."""
import copy
import importlib.util
import unittest
from pathlib import Path

s=importlib.util.spec_from_file_location('default_output',Path(__file__).with_name('default_output_continuation.py'))
x=importlib.util.module_from_spec(s);s.loader.exec_module(x)


class DefaultOutputTests(unittest.TestCase):
    def test_current_truncation_and_unsent_only_without_mutating_old_jobs(self):
        jobs=[{'id':f'case{i}--kimi--r2','case_id':f'case{i}','alias':'kimi','round':2,
               'body':{'model':'Pro/moonshotai/Kimi-K2.6','max_tokens':2048,'temperature':0}} for i in range(3)]
        state={'entries':[{'request_id':jobs[0]['id'],'status':'returned','usage_valid':True,'issues':['truncation','invalid_json']}]}
        m={'jobs':jobs,'baseline_entries':[]}
        before=copy.deepcopy((m,state))
        selected=x.jobs(m,state)
        self.assertEqual(len(selected),3)
        self.assertEqual(selected[0]['retry_of'],jobs[0]['id'])
        self.assertEqual(selected[1]['replaces_unattempted'],jobs[1]['id'])
        self.assertTrue(all('max_tokens' not in q['body'] for q in selected))
        self.assertTrue(all(q['id'] not in [j['id'] for j in jobs] for q in selected))
        self.assertEqual((m,state),before)

    def test_unknown_cannot_be_retried_by_changing_output_policy(self):
        m={'jobs':[{'id':'one'}],'baseline_entries':[]}
        for status,issues in [('unknown',[]),('submitted',[]),('returned',['model_mismatch'])]:
            with self.subTest(status=status),self.assertRaises(x.r.CheckFailure):
                x.jobs(m,{'entries':[{'request_id':'one','status':status,'issues':issues}]})


if __name__=='__main__':
    unittest.main()
