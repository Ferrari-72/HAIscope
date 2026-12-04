"""Authorized changed-output-policy continuation; never modifies old attempts."""
import argparse
import copy
import importlib.util
import json
from pathlib import Path

s=importlib.util.spec_from_file_location('default_completion',Path(__file__).with_name('complete_two_rounds.py'))
x=importlib.util.module_from_spec(s);s.loader.exec_module(x)
r=x.r
SEGMENT='default-output-continuation-v1'
AUTHORIZATION='不需要长度上限就继续跑吧'


def jobs(previous,state):
    tail=state['entries'][len(previous['baseline_entries']):]
    r.require(tail and len(tail)<=len(previous['jobs']), 'Unexpected previous tail.')
    for e,q in zip(tail,previous['jobs']):
        r.require(e['request_id']==q['id'],'Unexpected previous request order.')
    r.require(all(x.acceptable(e) for e in tail[:-1]),'Earlier anomaly preserved; no continuation.')
    last=tail[-1]
    r.require(last['status']=='returned' and last.get('usage_valid') is True
              and set(last.get('issues',[]))=={'truncation','invalid_json'},
              'Only the explicitly authorized current truncation may be retried.')
    result=[]
    for i,q in enumerate(previous['jobs'][len(tail)-1:]):
        q=copy.deepcopy(q);old=q['id']
        q.update(id=old+'--default-output',round=4,phase='remaining',intended_round=2)
        q['retry_of' if i==0 else 'replaces_unattempted']=old
        r.require(q['alias']=='kimi' and q['body'].get('max_tokens')==2048,'Unexpected model/output policy.')
        del q['body']['max_tokens']
        result.append(q)
    return result


def runner():
    x.SEGMENT=SEGMENT
    return x


def prepare(run):
    c,previous,_=x.load(run)
    with r.locked(c['global_ledger']):
        state=r.ledger(c)
        r.require(state['entries'][:len(previous['baseline_entries'])]==previous['baseline_entries'],'Old prefix changed.')
        r.require({k:v for k,v in state.items() if k!='entries'}==previous['baseline_metadata'],'Metadata changed.')
        selected=jobs(previous,state)
        old_tail=state['entries'][len(previous['baseline_entries']):]
        for e,q in zip(old_tail,previous['jobs']):
            r.require(e.get('fingerprint')==r.digest(q['body'])
                      and e.get('manifest_sha256')==r.digest(previous)
                      and e.get('execution_segment')==x.SEGMENT,'Previous response binding mismatch.')
            for kind in ('raw','usage','parsed'):
                r.require(r.digest(r.read(run/x.SEGMENT/kind/(q['id']+'.json')))==e.get(kind+'_digest'),
                          'Previous artifact mismatch.')
        r.require(selected[0]['retry_of']=='SocialTC-0371--kimi--r2','Unexpected stopped request.')
        r.require(len(state['entries'])==464 and len(selected)==8,'Expected current 464-entry stopped snapshot and eight jobs.')
        directory=run/SEGMENT;r.require(not directory.exists(),'Existing continuation preserved.')
        c=copy.deepcopy(c)
        # Management reserve remains full context, NOT a transmitted output cap.
        for q in selected:
            r.require(not x.quarantined(state['entries'],q),'Unknown/failed identical body cannot be retried.')
            model=next(m for m in c['models'] if m['alias']==q['alias'])
            r.budget(state['entries'],'remaining',r.reserve(q,model),c)
        pins={p.relative_to(run).as_posix():r.sha(p) for p in run.rglob('*')
              if p.is_file() and p.suffix in {'.json','.md'} and directory not in p.parents}
        manifest={'segment':SEGMENT,'authorization':AUTHORIZATION,'created_at':r.utcnow(),
                  'baseline_entries':state['entries'],'baseline_metadata':{k:v for k,v in state.items() if k!='entries'},
                  'config':c,'jobs':selected,'pins':pins,'blocked':previous['blocked'],
                  'output_policy':{'request_max_tokens':'omitted','provider_default':'not documented',
                                   'thinking':False,'source':'https://docs.siliconflow.cn/docs/api/chat-completions-post'},
                  'policy':'One authorized changed-policy retry of current returned truncation plus seven unsent cases; preserve old R2; no unknown retry, no automatic anomaly retry.'}
        r.atomic(directory/'manifest.json',manifest);r.atomic(directory/'requests.json',selected)
        r.atomic(directory/'seal.json',{'manifest_digest':r.digest(manifest),'requests_digest':r.digest(selected)})
        return {'planned':len(selected),'retry_of':selected[0]['retry_of'],'unattempted_replacements':7,
                'transmitted_max_tokens':False,'historical_entries_preserved':len(state['entries'])}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('command',choices=['prepare','run'])
    a=p.parse_args();run=r.active_path(r.DEFAULT_RUN)
    try:
        result=prepare(run) if a.command=='prepare' else runner().execute(run)
        print(json.dumps(result,ensure_ascii=True,indent=2))
    except r.CheckFailure as exc:
        p.exit(2,str(exc)+'\n')
    except Exception:
        p.exit(2,'Stopped on local data/I/O; no automatic retry.\n')


if __name__=='__main__':
    main()
