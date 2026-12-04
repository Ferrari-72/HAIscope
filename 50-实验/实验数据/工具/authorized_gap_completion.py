"""Five explicitly requested replacement answers; historical unknowns stay unresolved.
No automatic retry. Only this sealed, user-requested gap segment can make the
listed new attempts, with old exposure retained in every budget check.
"""
import argparse
import copy
import importlib.util
import json
from pathlib import Path

s=importlib.util.spec_from_file_location('gap_previous',Path(__file__).with_name('default_output_continuation.py'))
d=importlib.util.module_from_spec(s);s.loader.exec_module(d)
x=d.x;r=d.r
SEGMENT='authorized-gap-completion-v1'
AUTHORIZATION='补上缺口'
SLOTS=(('ToxiCN-train-1106','qwen',(1,2)),('SocialTC-1345','deepseek',(2,)),('SocialTC-0072','kimi',(1,2)))
HISTORICAL={'ToxiCN-train-1106--qwen--r1':'unknown','SocialTC-1345--deepseek--r2':'submitted',
            'SocialTC-0072--kimi--r1':'returned'}
original_quarantine=x.quarantined


def jobs(source,entries,authorization=AUTHORIZATION):
    r.require(authorization==AUTHORIZATION,'Specific gap authorization required.')
    by_id={e['request_id']:e for e in entries}
    for rid,status in HISTORICAL.items():
        e=by_id.get(rid,{})
        r.require(e.get('status')==status and not x.acceptable(e),'Gap inventory changed; recheck before planning.')
        if status=='returned':
            r.require(e.get('usage_valid') is True and set(e.get('issues',[]))=={'truncation','invalid_json'},'Unexpected failed output.')
    result=[]
    for cid,alias,rounds in SLOTS:
        for n in rounds:
            old=f'{cid}--{alias}--r{n}'
            r.require(old not in by_id or old in HISTORICAL,'Previously unattempted slot now attempted.')
            origin=old if old in source else f'{cid}--{alias}--r1'
            q=copy.deepcopy(source[origin][0])
            r.require(q['body'].get('max_tokens')==2048,'Unexpected original output policy.')
            q.update(id=old+'--authorized-gap',round=5 if n==1 else 6,phase='remaining',intended_round=n,
                     historical_attempt=old if old in by_id else None,source_request_id=origin,
                     manual_gap_authorization=AUTHORIZATION)
            del q['body']['max_tokens']
            result.append(q)
    return result


def permitted_quarantine(entries,q):
    """Permit only the sealed historical exceptions, never any newly failed attempt."""
    allowed={(cid,alias,n) for cid,alias,rounds in SLOTS for n in rounds}
    identity=(q.get('case_id'),q.get('alias'),q.get('intended_round'))
    expected=f'{identity[0]}--{identity[1]}--r{identity[2]}--authorized-gap'
    if (q.get('manual_gap_authorization')!=AUTHORIZATION or identity not in allowed
            or q.get('id')!=expected):
        return original_quarantine(entries,q)
    return original_quarantine([e for e in entries if e.get('request_id') not in HISTORICAL],q)


def runner():
    x.SEGMENT=SEGMENT
    x.quarantined=permitted_quarantine
    return x


def prepare(run):
    previous=d.runner();c,m,seal=previous.load(run)
    with r.locked(c['global_ledger']):
        _,_,state=previous.guard(run,seal,r.ledger(c)['entries'])
        r.require(len(state['entries'])==472,'Expected verified 472-entry baseline.')
        selected=jobs(x.sources(run),state['entries'])
        directory=run/SEGMENT;r.require(not directory.exists(),'Existing gap segment preserved.')
        for q in selected:
            r.require(not permitted_quarantine(state['entries'],q),'New unresolved body blocks authorized gap.')
            model=next(a for a in c['models'] if a['alias']==q['alias'])
            r.budget(state['entries'],'remaining',r.reserve(q,model),c)
        pins={p.relative_to(run).as_posix():r.sha(p) for p in run.rglob('*')
              if p.is_file() and p.suffix in {'.json','.md'} and directory not in p.parents}
        manifest={'segment':SEGMENT,'authorization':AUTHORIZATION,'created_at':r.utcnow(),
                  'baseline_entries':state['entries'],'baseline_metadata':{k:v for k,v in state.items() if k!='entries'},
                  'config':c,'jobs':selected,'pins':pins,
                  'historical_exceptions':HISTORICAL,
                  'policy':'User explicitly requested filling the three named historical gaps after disclosure. Five new independent answers; old unknown/submitted may have executed and may be billed; preserve status and reserves. No automatic retry after any new anomaly. Omit client max_tokens under preceding authorization; platform defaults still apply. Replacement coverage is not original same-parameter R1/R2 statistics.'}
        r.atomic(directory/'manifest.json',manifest);r.atomic(directory/'requests.json',selected)
        r.atomic(directory/'seal.json',{'manifest_digest':r.digest(manifest),'requests_digest':r.digest(selected)})
        return {'planned':len(selected),'historical_entries_preserved':len(state['entries']),
                'historical_unknowns_reconciled':False,'client_max_tokens':'omitted',
                'old_unknown_reserves_retained':True}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('command',choices=['prepare','run','validate'])
    a=p.parse_args();run=r.active_path(r.DEFAULT_RUN)
    try:
        if a.command=='prepare':result=prepare(run)
        elif a.command=='run':result=runner().execute(run)
        else:
            z=runner();c,m,seal=z.load(run);_,_,state=z.guard(run,seal,r.ledger(c)['entries'])
            result={'new_calls':len(state['entries'])-len(m['baseline_entries']),'planned':len(m['jobs']),'history_preserved':True}
        print(json.dumps(result,ensure_ascii=True,indent=2))
    except r.CheckFailure as exc:p.exit(2,str(exc)+'\n')
    except Exception:p.exit(2,'Stopped on local data/I/O; no automatic retry.\n')


if __name__=='__main__':main()
