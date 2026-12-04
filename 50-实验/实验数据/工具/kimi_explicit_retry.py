"""Two independent Kimi gap answers explicitly requested after disclosed timeouts."""
import argparse
import copy
import importlib.util
import json
from pathlib import Path

s=importlib.util.spec_from_file_location('explicit_kimi_previous',Path(__file__).with_name('kimi_final_gap.py'))
k=importlib.util.module_from_spec(s);s.loader.exec_module(k)
x=k.x;r=k.r
SEGMENT='kimi-explicit-retry-v1'
AUTHORIZATION='那就发起kimi请求'
CASE=k.CASE
PRIOR=CASE+'--kimi--r1--renewed-gap'
EXCEPTIONS=k.EXCEPTIONS|{PRIOR}
TIMEOUT=k.TIMEOUT


def jobs(previous,entries):
    by_id={e['request_id']:e for e in entries}
    stopped=by_id.get(PRIOR,{})
    r.require(previous.get('segment')==k.SEGMENT and stopped.get('status')=='unknown'
              and stopped.get('issues')==['transport_failure'],
              'Expected disclosed renewed Kimi timeout; changed inventory requires review.')
    source=[q for q in previous['jobs'] if q.get('case_id')==CASE and q.get('alias')=='kimi']
    r.require(len(source)==2 and [q['intended_round'] for q in source]==[1,2],
              'Exactly two unchanged Kimi gap slots required.')
    r.require(source[0]['id']==PRIOR and source[1]['id']==CASE+'--kimi--r2--renewed-gap'
              and source[1]['id'] not in by_id,'Prior second slot must remain unattempted.')
    selected=[]
    for old in source:
        q=copy.deepcopy(old);n=q['intended_round']
        r.require(q['body']['model']=='Pro/moonshotai/Kimi-K2.6'
                  and 'max_tokens' not in q['body'] and q['body'].get('enable_thinking') is False,
                  'Preserve exact model, disabled thinking and omitted client output cap.')
        q.update(id=f'{CASE}--kimi--r{n}--explicit-retry',round=9 if n==1 else 10,
                 previous_gap_request_id=old['id'],manual_gap_authorization=AUTHORIZATION)
        r.require(q['id'] not in by_id,'Explicitly authorized request already attempted.')
        selected.append(q)
    r.require(selected[0]['body']==selected[1]['body'],'Independent calls require identical frozen inputs.')
    return selected


def quarantined(entries,q):
    n=q.get('intended_round')
    exact=(q.get('case_id')==CASE and q.get('alias')=='kimi' and n in (1,2)
           and q.get('id')==f'{CASE}--kimi--r{n}--explicit-retry'
           and q.get('manual_gap_authorization')==AUTHORIZATION)
    checked=[e for e in entries if e.get('request_id') not in EXCEPTIONS] if exact else entries
    return k.g.original_quarantine(checked,q)


def runner():
    x.SEGMENT=SEGMENT;x.quarantined=quarantined;r.http_json=k.http_json
    return x


def prepare(run):
    s=importlib.util.spec_from_file_location('explicit_kimi_prior_review',Path(__file__).with_name('render_kimi_final_gap.py'))
    prior=importlib.util.module_from_spec(s);s.loader.exec_module(prior)
    c,_,_=k.runner().load(run)
    with r.locked(c['global_ledger']):
        actual,c,previous,state,tail,_,_,_=prior.collect()
        r.require(actual==run and len(state['entries'])==477 and len(tail)==1
                  and tail[0]['request_id']==PRIOR and not x.acceptable(tail[0]),
                  'Expected verified stopped 477-entry snapshot.')
        error=r.read(run/k.SEGMENT/'errors'/(PRIOR+'.json'))
        r.require(error.get('type')=='timeout' and error.get('timeout') is True,
                  'Expected disclosed 600-second timeout evidence.')
        selected=jobs(previous,state['entries'])
        directory=run/SEGMENT;r.require(not directory.exists(),'Existing explicit segment preserved.')
        r.require(not x.stopped(run),'Stop requested.')
        model=next(a for a in c['models'] if a['alias']=='kimi')
        total=sum((r.reserve(q,model) for q in selected),r.Decimal(0))
        r.budget(state['entries'],'remaining',total,c)
        for q in selected:
            r.require(not quarantined(state['entries'],q),'Another unresolved request blocks collection.')
        pins={p.relative_to(run).as_posix():r.sha(p) for p in run.rglob('*')
              if p.is_file() and p.suffix in {'.json','.md'} and directory not in p.parents}
        manifest={'segment':SEGMENT,'authorization':AUTHORIZATION,'created_at':r.utcnow(),
                  'baseline_entries':state['entries'],
                  'baseline_metadata':{a:b for a,b in state.items() if a!='entries'},
                  'config':c,'jobs':selected,'pins':pins,'historical_exceptions':sorted(EXCEPTIONS),
                  'transport_timeout_seconds':TIMEOUT,
                  'policy':'User explicitly requested Kimi calls after disclosure of two timeouts. Two new independent answers for SocialTC-0072 only. Preserve every old status, reserve, request, response and original statistic. Exact previously authorized body, omitted max_tokens, thinking disabled. Serial requests, submitted ledger before POST, 600-second socket timeout, no automatic retry, stop and block restart on any new anomaly.'}
        r.atomic(directory/'manifest.json',manifest);r.atomic(directory/'requests.json',selected)
        r.atomic(directory/'seal.json',{'manifest_digest':r.digest(manifest),'requests_digest':r.digest(selected)})
        return {'planned':len(selected),'only_model':'kimi','case':CASE,'baseline_entries_preserved':477,
                'transport_timeout_seconds':TIMEOUT,'new_management_reserve_cny':str(total),
                'old_unknowns_and_reserves_preserved':True}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('command',choices=['prepare','run','validate'])
    a=p.parse_args();run=r.active_path(r.DEFAULT_RUN)
    try:
        if a.command=='prepare':result=prepare(run)
        elif a.command=='run':result=runner().execute(run)
        else:
            z=runner();c,m,seal=z.load(run);_,_,state=z.guard(run,seal,r.ledger(c)['entries'])
            result={'planned':len(m['jobs']),'new_calls':len(state['entries'])-len(m['baseline_entries']),
                    'history_preserved':True}
        print(json.dumps(result,ensure_ascii=True,indent=2))
    except r.CheckFailure as exc:p.exit(2,str(exc)+'\n')
    except Exception:p.exit(2,'Stopped on local data/I/O; no automatic retry.\n')


if __name__=='__main__':main()
