"""Replacement coverage is explicit, never silently overwrites original rounds."""
import copy
import importlib.util
import unittest
from pathlib import Path

s=importlib.util.spec_from_file_location('gap_review',Path(__file__).with_name('render_gap_review.py'))
v=importlib.util.module_from_spec(s)
if Path(s.origin).exists():s.loader.exec_module(v)


class GapReviewTests(unittest.TestCase):
    def test_overlay_requires_missing_legal_slot_and_keeps_original_snapshot(self):
        self.assertTrue(callable(getattr(v,'overlay',None)),'Explicit replacement overlay missing')
        old={('one','qwen',1):{'usable':False,'status':'unknown'}}
        before=copy.deepcopy(old)
        new={'usable':True,'status':'returned','value':{'label':'无毒'}}
        q={'case_id':'one','alias':'qwen','intended_round':1}
        result=v.overlay(old,[(q,new)])
        self.assertEqual(old,before)
        self.assertEqual(result[('one','qwen',1)]['value']['label'],'无毒')
        with self.assertRaises(ValueError):v.overlay(result,[(q,new)])
        with self.assertRaises(ValueError):v.overlay(old,[(q,{'usable':False})])

    def test_partial_coverage_does_not_promote_unknown_or_unattempted_slots(self):
        self.assertTrue(callable(getattr(v,'coverage',None)),'Partial coverage helper missing')
        cases=[{'id':'one'}]
        observations={('one',a,n):{'usable':True,'value':{'label':'无毒'}}
                      for a in ('qwen','deepseek') for n in (1,2)}
        observations[('one','kimi',1)]={'usable':False,'status':'unknown'}
        self.assertEqual(v.coverage(cases,observations),{'qwen':1,'deepseek':1,'kimi':0})


if __name__=='__main__':unittest.main()
