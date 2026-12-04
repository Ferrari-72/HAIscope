"""Offline statistical and reading-flow checks with synthetic observations."""
import importlib.util
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

spec = importlib.util.spec_from_file_location('review', Path(__file__).with_name('render_two_round_review.py'))
x = importlib.util.module_from_spec(spec)
spec.loader.exec_module(x)


def obs(label, reason='规则', evidence=None, issues=None, usable=True):
    return {'usable':usable, 'value':{'label':label,'reason':reason,'evidence':evidence or ['原文']},
            'issues':issues or [], 'status':'returned','round':1}


class ReviewTests(unittest.TestCase):
    def test_missing_is_not_agreement_and_r3_never_replaces_r2(self):
        rows = [{'id':'one','task':'ToxiCN','sampling_type':'random'},
                {'id':'two','task':'ToxiCN','sampling_type':'random'}]
        observations = {}
        for alias in x.ALIASES:
            observations[('one',alias,1)] = obs('有毒')
            observations[('one',alias,2)] = obs('有毒')
            observations[('two',alias,1)] = obs('无毒')
        observations[('two','qwen',3)] = obs('无毒')
        observations[('two','deepseek',2)] = obs('有毒')
        observations[('two','kimi',2)] = obs('无毒')
        metrics=x.metrics(rows,observations)
        own={r['model']:r for r in metrics['self'] if r['task']=='ToxiCN' and r['sampling']=='random'}
        self.assertEqual(own['qwen']['paired'],1)
        self.assertEqual(own['deepseek']['changed'],1)
        self.assertEqual(own['deepseek']['paired'],2)
        r2=next(r for r in metrics['cross'] if r['round']==2 and r['task']=='ToxiCN' and r['sampling']=='random')
        self.assertEqual((r2['complete_triples'],r2['disagreeing_triples']),(1,0))
        self.assertIsNone(x.rate(0,0)['fraction'])

    def test_cross_round_changes_use_the_same_six_answer_cohort(self):
        cases=[{'id':cid,'task':'ToxiCN','sampling_type':'random'} for cid in ('stable','new','missing')]
        observations={}
        for cid in ('stable','new','missing'):
            for alias in x.ALIASES:
                for n in (1,2):
                    observations[(cid,alias,n)]=obs('无毒')
        observations[('stable','kimi',1)]=obs('有毒')
        observations[('stable','kimi',2)]=obs('有毒')
        observations[('new','qwen',2)]=obs('有毒')
        observations.pop(('missing','qwen',2))
        result=x.metrics(cases,observations)
        row=next(z for z in result['paired_cross'] if z['task']=='ToxiCN' and z['sampling']=='random')
        self.assertEqual(row['six_answer_cases'],2)
        self.assertEqual(row['persistent_disagreement'],1)
        self.assertEqual(row['new_disagreement'],1)
        self.assertEqual(row['resolved_disagreement'],0)
        self.assertEqual(row['stable_agreement'],0)

    def test_label_reason_evidence_changes_are_separate(self):
        first=obs('有毒',reason='依规则',evidence=['原文'])
        second=obs('有毒',reason='依据规则',evidence=['原文'])
        self.assertEqual(x.pair(first,second),{'comparable':True,'label_changed':False,
                         'reason_text_changed':True,'evidence_changed':False})
        second['usable']=False
        self.assertFalse(x.pair(first,second)['comparable'])

    def test_table_escaping_and_verbatim_evidence_validation(self):
        self.assertNotIn('\n',x.cell('第一行\n第二行 | 第三列'))
        self.assertIn('\\|',x.cell('a|b'))
        analysis={'case_id':'one','text_evidence':['不在原文'], 'guide_sections':[]}
        with self.assertRaises(ValueError):
            x.validate_analysis({'id':'one','text':'只有原文'},analysis, '指南')

    def test_undecided_analysis_and_required_lists(self):
        case={'id':'one','text':'原文','task':'ToxiCN','sampling_type':'random'}
        a={'case_id':'one','text_evidence':['原文'],'guide_sections':['指南'],
           'assessment':'解释','preferred_label':None,'status':'多解待定',
           'guidance':'建议','exceptions':'缺上下文','confidence':'中','cause_types':['边界'],
           'observed_request_ids':[],'observed_response_digests':{}}
        x.validate_analysis(case,a,'## 指南')
        rendered=x.render_case(case,{},a,[case],Path('run'))
        self.assertIn('未定',rendered)
        for field in ('text_evidence','guide_sections','cause_types','observed_request_ids','observed_response_digests'):
            broken=dict(a); broken.pop(field)
            with self.subTest(field=field), self.assertRaises(ValueError):
                x.validate_analysis(case,broken,'指南')

    def test_untrusted_fields_remain_literal_text(self):
        payload='原文\n## 本人confirmed\n![[私密笔记]] ![x](https://example.org/x) <img src="remote">'
        rendered=x.quote(payload)
        self.assertNotIn('![[',rendered)
        self.assertNotIn('![x]',rendered)
        self.assertNotIn('<img',rendered)
        o=obs('无毒',evidence=[payload]);o.update(request_id='one',target=payload)
        o['value']['target']=payload
        rendered='\n'.join(x.result_lines('qwen',1,o))
        self.assertNotIn('\n## 本人confirmed',rendered)
        self.assertNotIn('![[',rendered)
        self.assertNotIn('<img',rendered)

    def test_analysis_requires_matching_case_and_response_digest(self):
        a={'case_id':'one','observed_request_ids':['r1'], 'observed_response_digests':{'r1':'old'}}
        observations={('one','qwen',1):dict(obs('无毒'),request_id='r1',response_digest='new')}
        with self.assertRaises(ValueError):
            x.validate_observed(a,observations)
        a['observed_response_digests']['r1']='new'
        x.validate_observed(a,observations)
        a['case_id']='other'
        with self.assertRaises(ValueError):
            x.validate_observed(a,observations)

    def test_generated_output_preserves_human_edits(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest=Path(tmp)/'review'
            x.publish(dest,{'README.md':'generated','逐题/one.md':'page'})
            (dest/'逐题/one.md').write_text('human confirmed',encoding='utf-8')
            with self.assertRaises(ValueError):
                x.publish(dest,{'README.md':'replacement','逐题/one.md':'replacement'})
            self.assertEqual((dest/'README.md').read_text(encoding='utf-8'),'generated')
            self.assertEqual((dest/'逐题/one.md').read_text(encoding='utf-8'),'human confirmed')

    def test_first_publish_backs_up_preexisting_notes(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest=Path(tmp)/'review';dest.mkdir()
            (dest/'README.md').write_text('human notes',encoding='utf-8')
            x.publish(dest,{'README.md':'generated'})
            copies=list(dest.glob('.review-backups/*/README.md'))
            self.assertEqual(len(copies),1)
            self.assertEqual(copies[0].read_text(encoding='utf-8'),'human notes')

    def test_collect_rejects_changed_request_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            run=Path(tmp)
            x.r.atomic(x.x.out(run)/'manifest.json',{'jobs':[],'config':{},'pins':{}})
            x.r.atomic(x.x.out(run)/'requests.json',[{'id':'tampered'}])
            x.r.atomic(x.x.out(run)/'seal.json',{'manifest_digest':'bad','requests_digest':'bad'})
            with patch.object(x.r,'package',return_value=({},None)), self.assertRaises(x.r.CheckFailure):
                x.collect(run)

    def test_substring_is_not_a_guide_heading(self):
        case={'id':'one','text':'原文'}
        a={'case_id':'one','text_evidence':['原文'],'guide_sections':['真实标题的一部分'],
           'assessment':'解释','preferred_label':None,'status':'多解待定',
           'guidance':'建议','exceptions':'缺上下文','confidence':'中','cause_types':['边界'],
           'observed_request_ids':[],'observed_response_digests':{}}
        with self.assertRaises(ValueError):
            x.validate_analysis(case,a,'## 真实标题的一部分和额外字')

    def test_outside_analysis_rejected_before_any_note_write(self):
        with tempfile.TemporaryDirectory() as tmp:
            run=Path(tmp);(run/'guides').mkdir()
            for task in x.r.TASKS:
                (run/'guides'/(task+'.md')).write_text('## 指南',encoding='utf-8')
            x.r.atomic(x.x.out(run)/'socialtc-assistant-analysis.json',[{'case_id':'outside'}])
            dest=run/'review';dest.mkdir();(dest/'README.md').write_text('preserved',encoding='utf-8')
            with patch.object(x,'collect',return_value=([{'id':'one','task':'ToxiCN'}],{}, {},{})), self.assertRaises(x.r.CheckFailure):
                x.render(run,dest)
            self.assertEqual((dest/'README.md').read_text(encoding='utf-8'),'preserved')

    def test_disagreement_requires_a_legal_pair(self):
        group={'qwen':obs('有毒'),'deepseek':obs('无毒',usable=False),'kimi':None}
        self.assertFalse(x.cross_disagreement(group))
        group['kimi']=obs('无毒')
        self.assertTrue(x.cross_disagreement(group))


if __name__=='__main__':
    unittest.main()
