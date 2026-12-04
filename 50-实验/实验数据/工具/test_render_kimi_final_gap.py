"""Offline checks for renewed Kimi coverage and response-bound review."""
import copy
import importlib.util
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import json

s=importlib.util.spec_from_file_location('kimi_review',Path(__file__).with_name('render_kimi_final_gap.py'))
v=importlib.util.module_from_spec(s)
if Path(s.origin).exists():s.loader.exec_module(v)


class KimiReviewTests(unittest.TestCase):
    def fixture(self):
        current={('SocialTC-0072',a,n):{'request_id':f'{a}-{n}','usable':True,
                 'value':{'label':'点评评价'},'response_digest':f'digest-{a}-{n}'}
                 for a in ('qwen','deepseek') for n in (1,2)}
        jobs=[{'case_id':'SocialTC-0072','alias':'kimi','intended_round':n} for n in (1,2)]
        answers=[{'request_id':f'kimi-{n}','usable':True,'value':{'label':'点评评价'},
                  'response_digest':f'digest-kimi-{n}'} for n in (1,2)]
        return current,jobs,answers

    def test_unknown_and_unattempted_answers_do_not_complete_coverage(self):
        self.assertTrue(callable(getattr(v,'updated_view',None)),'Renewed coverage helper missing')
        current,jobs,answers=self.fixture();before=copy.deepcopy(current)
        partial=v.updated_view(current,[(jobs[0],answers[0]),(jobs[1],{'usable':False,'status':'unknown'})])
        self.assertEqual(v.g.coverage([{'id':'SocialTC-0072'}],partial)['kimi'],0)
        self.assertEqual(current,before)
        complete=v.updated_view(current,list(zip(jobs,answers)))
        self.assertEqual(v.g.coverage([{'id':'SocialTC-0072'}],complete)['kimi'],1)
        with self.assertRaises(ValueError):v.updated_view(complete,[(jobs[0],answers[0])])

    def test_reason_review_must_bind_every_current_usable_response(self):
        self.assertTrue(callable(getattr(v,'validate_review',None)),'Response-bound review missing')
        current,jobs,answers=self.fixture()
        current=v.updated_view(current,list(zip(jobs,answers)))
        review={'preferred_label':'点评评价','assessment':'逐份核对原文、指南与最终理由。',
                'observed_response_digests':{o['request_id']:o['response_digest'] for o in current.values()}}
        v.validate_review(review,current,['点评评价'])
        review['observed_response_digests'].pop('kimi-2')
        with self.assertRaises(ValueError):v.validate_review(review,current,['点评评价'])

    def test_partial_result_publishes_five_response_review_and_assessment(self):
        current,jobs,answers=self.fixture()
        current=v.updated_view(current,[(jobs[0],answers[0])])
        answers[0].update(status='returned',issues=[])
        failed={'request_id':'kimi-2','usable':False,'status':'unknown','value':None,'issues':['transport_failure']}
        for n,q in enumerate(jobs,1):q.update(id=f'kimi-{n}',round=6+n)
        review={'preferred_label':'点评评价','assessment':'已核对当前五份合法答案，第二份Kimi未知不作标签。',
                'observed_response_digests':{o['request_id']:o['response_digest'] for o in current.values()}}
        with TemporaryDirectory() as folder:
            root=Path(folder);run=root/'run';dest=root/'review'
            (run/v.k.SEGMENT).mkdir(parents=True);(dest/'逐题').mkdir(parents=True)
            name='逐题/'+v.k.CASE+'.md'
            (dest/'README.md').write_text('# 入口\n\n'+v.g.MARKER+'\n\n历史状态。\n',encoding='utf-8')
            (dest/name).write_text('# '+v.k.CASE+'\n\n## 原文\n\n合成测试原文。\n\n'+v.g.MARKER+'\n',encoding='utf-8')
            index={p:v.r.sha(dest/p) for p in ('README.md',name)}
            (dest/'.generated-review.json').write_text(json.dumps(index),encoding='utf-8')
            (run/v.k.SEGMENT/'assistant-analysis.json').write_text(json.dumps(review,ensure_ascii=False),encoding='utf-8')
            (run/v.k.SEGMENT/'errors').mkdir()
            (run/v.k.SEGMENT/'errors'/'kimi-2.json').write_text(json.dumps({'type':'timeout','timeout':True,'http_status':None}),encoding='utf-8')
            result=(run,{'labels':{'SocialTC':['点评评价']}},{'jobs':jobs,'baseline_entries':[],'transport_timeout_seconds':600},{},
                    [{'request_id':'kimi-1','status':'returned','usage_valid':True,'issues':[],'cost_cny':'0.01'},
                     {'request_id':'kimi-2','status':'unknown','issues':['transport_failure'],'cost_cny':None,'reserve_cny':'7.272466'}],
                    [{'id':v.k.CASE,'task':'SocialTC','sampling_type':'random'}],current,
                    [(jobs[0],answers[0]),(jobs[1],failed)])
            with patch.object(v,'collect',return_value=result),patch.object(v,'Path',return_value=dest):
                summary=v.render()
            page=(dest/name).read_text(encoding='utf-8')
            self.assertIn('### 5份当前合法答案的助手原因复核',page)
            self.assertIn(review['assessment'],page)
            self.assertIn('**助手倾向：** 点评评价',page)
            self.assertNotIn('六份当前合法答案的助手原因复核',page)
            self.assertEqual(summary['reviewed_cases'],1)
            self.assertFalse(summary['complete'])


if __name__=='__main__':unittest.main()
