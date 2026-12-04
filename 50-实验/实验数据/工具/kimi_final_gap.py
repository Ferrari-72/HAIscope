"""Two new Kimi answers under renewed authorization after a disclosed timeout."""
import argparse
import copy
import importlib.util
import json
from pathlib import Path

s=importlib.util.spec_from_file_location('kimi_gap_previous',Path(__file__).with_name('authorized_gap_completion.py'))
g=importlib.util.module_from_spec(s);s.loader.exec_module(g)
x=g.x;r=g.r
SEGMENT='kimi-final-gap-v1'
AUTHORIZATION='那把这个补上啊kimi的'
CASE='SocialTC-0072'
PRIOR=CASE+'--kimi--r1--authorized-gap'
EXCEPTIONS={CASE+'--kimi--r1',PRIOR}
TIMEOUT=600


def jobs(previous,entries):
    by_id={e['request_id']:e for e in entries}
    stopped=by_id.get(PRIOR,{})
    r.require(stopped.get('status')=='unknown' and stopped.get('issues')==['transport_failure'],
              'Expected disclosed Kimi timeout; changed inventory requires review.')
    source=[q for q in previous['jobs'] if q.get('case_id')==CASE and q.get('alias')=='kimi']
    r.require(len(source)==2 and [q['intended_round'] for q in source]==[1,2], 'Exactly two Kimi slots required.')
    r.require(source[1]['id'] not in by_id,'Second prior slot was already attempted.')
    result=[]
    for q in source:
        q=copy.deepcopy(q)
        r.require(q['body']['model']=='Pro/moonshotai/Kimi-K2.6' and 'max_tokens' not in q['body'],
                  'Preserve exact model and omitted client output cap.')
        q.update(id=f'{CASE}--kimi--r{q["intended_round"]}--renewed-gap',
                 round=7 if q['intended_round']==1 else 8,
                 previous_gap_request_id=q['id'],manual_gap_authorization=AUTHORIZATION)
        r.require(q['id'] not in by_id,'Renewed request already attempted.')
        result.append(q)
    r.require(result[0]['body']==result[1]['body'],'Independent calls must use identical frozen inputs.')
    return result


def quarantined(entries,q):
    n=q.get('intended_round')
    exact=(q.get('case_id')==CASE and q.get('alias')=='kimi' and n in (1,2)
           and q.get('id')==f'{CASE}--kimi--r{n}--renewed-gap'
           and q.get('manual_gap_authorization')==AUTHORIZATION)
    checked=[e for e in entries if e.get('request_id') not in EXCEPTIONS] if exact else entries
    return g.original_quarantine(checked,q)


def http_json(body,key):
    status=headers=None
    request=r.Request(r.ENDPOINT,data=json.dumps(body,ensure_ascii=False).encode('utf-8'),
                      headers={'Authorization':'Bearer '+key,'Content-Type':'application/json','Accept':'application/json'})
    try:
        with r.build_opener(r.ProxyHandler({}),r.NoRedirect()).open(request,timeout=TIMEOUT) as response:
            status,headers=response.status,response.headers
            return json.load(response)
    except r.HTTPError as exc:
        metadata=r.safe_error(exc,exc.code,exc.headers,key);exc.close()
        raise r.NetworkFailure(metadata) from None
    except Exception as exc:
        raise r.NetworkFailure(r.safe_error(exc,status,headers,key)) from None


def runner():
    x.SEGMENT=SEGMENT;x.quarantined=quarantined;r.http_json=http_json
    return x


def prepare(run):
    s=importlib.util.spec_from_file_location('kimi_prior_review',Path(__file__).with_name('render_gap_review.py'))
    prior=importlib.util.module_from_spec(s);s.loader.exec_module(prior)
    c,m,_=g.runner().load(run)
    with r.locked(c['global_ledger']):
        _,_,previous,state,tail,_,_,_,_,_=prior.collect()
        r.require(len(state['entries'])==476 and len(tail)==4,'Expected current stopped 476-entry snapshot.')
        r.require(all(x.acceptable(e) for e in tail[:3]) and tail[-1]['request_id']==PRIOR,
                  'Prior completed answers or stop changed.')
        error=r.read(run/g.SEGMENT/'errors'/(PRIOR+'.json'))
        r.require(error.get('type')=='timeout' and error.get('timeout') is True,'Expected timeout evidence.')
        selected=jobs(previous,state['entries'])
        directory=run/SEGMENT;r.require(not directory.exists(),'Existing renewed segment preserved.')
        for q in selected:
            r.require(not quarantined(state['entries'],q),'Another unresolved request blocks collection.')
            model=next(a for a in c['models'] if a['alias']=='kimi')
            r.budget(state['entries'],'remaining',r.reserve(q,model),c)
        pins={p.relative_to(run).as_posix():r.sha(p) for p in run.rglob('*')
              if p.is_file() and p.suffix in {'.json','.md'} and directory not in p.parents}
        manifest={'segment':SEGMENT,'authorization':AUTHORIZATION,'created_at':r.utcnow(),
                  'baseline_entries':state['entries'],'baseline_metadata':{k:v for k,v in state.items() if k!='entries'},
                  'config':c,'jobs':selected,'pins':pins,'historical_exceptions':sorted(EXCEPTIONS),
                  'transport_timeout_seconds':TIMEOUT,
                  'policy':'Two new independent Kimi answers after user renewed authorization following disclosed timeout. Preserve all old unknowns, failures, reserves and original statistics. Exact same request bodies as prior omitted-max_tokens attempt. Wait up to 600 seconds per socket operation; no automatic retries; any new response/usage/transport anomaly stops and blocks restart.'}
        r.atomic(directory/'manifest.json',manifest);r.atomic(directory/'requests.json',selected)
        r.atomic(directory/'seal.json',{'manifest_digest':r.digest(manifest),'requests_digest':r.digest(selected)})
        return {'planned':2,'only_model':'kimi','baseline_entries_preserved':476,
                'transport_timeout_seconds':TIMEOUT,'max_tokens':'omitted','old_unknown_reserves_retained':True}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('command',choices=['prepare','run','validate'])
    a=p.parse_args();run=r.active_path(r.DEFAULT_RUN)
    try:
        if a.command=='prepare':result=prepare(run)
        elif a.command=='run':result=runner().execute(run)
        else:
            z=runner();c,m,seal=z.load(run);_,_,state=z.guard(run,seal,r.ledger(c)['entries'])
            result={'planned':2,'new_calls':len(state['entries'])-len(m['baseline_entries']),'history_preserved':True}
        print(json.dumps(result,ensure_ascii=True,indent=2))
    except r.CheckFailure as exc:p.exit(2,str(exc)+'\n')
    except Exception:p.exit(2,'Stopped on local data/I/O; no automatic retry.\n')


if __name__=='__main__':main()
