"""Offline reading supplement preserves original R2 statistics."""
import importlib.util
import unittest
from pathlib import Path

s=importlib.util.spec_from_file_location('supplement',Path(__file__).with_name('render_default_output_review.py'))
x=importlib.util.module_from_spec(s);s.loader.exec_module(x)


class SupplementTests(unittest.TestCase):
    def test_changed_policy_results_are_not_presented_as_identical_parameters(self):
        a={'usable':True,'value':{'label':'百科知识','reason':'兼容性','evidence':['原文']}}
        b={'usable':True,'value':{'label':'问答对话','reason':'提问回答','evidence':['原文']},
           'request_id':'one--default-output','status':'returned','issues':[]}
        text=x.section(a,b)
        self.assertIn('参数改变',text)
        self.assertIn('百科知识',text)
        self.assertIn('问答对话',text)
        self.assertIn('原R2',text)
        self.assertEqual(a['value']['label'],'百科知识')


if __name__=='__main__':
    unittest.main()
