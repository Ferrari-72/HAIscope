"""Offline tests for exactly two newly authorized Kimi gap attempts."""
import copy
import importlib.util
import unittest
from pathlib import Path
from unittest.mock import patch

s=importlib.util.spec_from_file_location('final_gap',Path(__file__).with_name('kimi_final_gap.py'))
k=importlib.util.module_from_spec(s)
if Path(s.origin).exists():s.loader.exec_module(k)


class FinalGapTests(unittest.TestCase):
    def fixture(self):
        m={'jobs':[{'id':f'SocialTC-0072--kimi--r{n}--authorized-gap','case_id':'SocialTC-0072',
                    'alias':'kimi','intended_round':n,'body':{'model':'Pro/moonshotai/Kimi-K2.6','messages':['original']}}
                   for n in (1,2)]}
        e={'request_id':m['jobs'][0]['id'],'status':'unknown','issues':['transport_failure']}
        return m,[e]

    def test_only_two_kimi_slots_and_no_new_unknown_bypass(self):
        self.assertTrue(callable(getattr(k,'jobs',None)),'Two-slot selector missing')
        m,entries=self.fixture();before=copy.deepcopy((m,entries))
        selected=k.jobs(m,entries)
        self.assertEqual([(q['alias'],q['intended_round']) for q in selected],[('kimi',1),('kimi',2)])
        self.assertEqual((m,entries),before)
        self.assertTrue(all(q['body']==m['jobs'][0]['body'] for q in selected))
        entries[0]['fingerprint']=k.r.digest(selected[0]['body'])
        self.assertFalse(k.quarantined(entries,selected[0]))
        wrong=copy.deepcopy(selected[0]);wrong['id']='other'
        self.assertTrue(k.quarantined(entries,wrong))
        entries.append(dict(entries[0],request_id=selected[0]['id']))
        self.assertTrue(k.quarantined(entries,selected[1]))

    def test_live_transport_uses_extended_timeout_without_retries(self):
        self.assertTrue(callable(getattr(k,'http_json',None)),'Extended transport missing')
        r=k.r
        response=unittest.mock.MagicMock()
        response.__enter__.return_value=response;response.status=200;response.headers={}
        response.read.return_value=b'{"ok":true}'
        opener=unittest.mock.Mock();opener.open.return_value=response
        with patch.object(r,'build_opener',return_value=opener):
            self.assertEqual(k.http_json({'model':'synthetic'},'synthetic-key'),{'ok':True})
        self.assertEqual(opener.open.call_args.kwargs['timeout'],600)
        self.assertEqual(opener.open.call_count,1)
        opener.open.side_effect=TimeoutError()
        with patch.object(r,'build_opener',return_value=opener):
            with self.assertRaises(r.NetworkFailure):k.http_json({'model':'synthetic'},'synthetic-key')
        self.assertEqual(opener.open.call_count,2)


if __name__=='__main__':unittest.main()
