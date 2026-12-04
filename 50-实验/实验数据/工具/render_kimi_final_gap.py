"""Publish renewed Kimi answers with preserved historical snapshots."""
import importlib.util
import json
from decimal import Decimal
from pathlib import Path

s=importlib.util.spec_from_file_location('renewed_kimi',Path(__file__).with_name('kimi_final_gap.py'))
k=importlib.util.module_from_spec(s);s.loader.exec_module(k)
s=importlib.util.spec_from_file_location('prior_gap_review',Path(__file__).with_name('render_gap_review.py'))
g=importlib.util.module_from_spec(s);s.loader.exec_module(g)
v=g.v;r=k.r
MARKER='## 最新状态：Kimi再次授权补答'


def updated_view(current,attempts):
    return g.overlay(current,[(q,o) for q,o in attempts if o.get('usable')])


def validate_review(review,current,labels):
    expected={o['request_id']:o['response_digest'] for (cid,alias,n),o in current.items()
              if cid==k.CASE and o['usable']}
    if (review.get('observed_response_digests')!=expected
            or not isinstance(review.get('assessment'),str) or not review['assessment'].strip()
            or review.get('preferred_label') not in labels):
        raise ValueError('Review must bind all current usable responses and a valid assessment.')


def collect():
    run=r.active_path(r.DEFAULT_RUN);x=k.runner();c,m,seal=x.load(run);state=r.ledger(c)
    n=len(m['baseline_entries']);tail=state['entries'][n:]
    r.require(state['entries'][:n]==m['baseline_entries'] and
              {a:b for a,b in state.items() if a!='entries'}==m['baseline_metadata'],'Historical ledger changed.')
    r.require(len(tail)<=len(m['jobs']),'Unexpected renewed tail.')
    for i,(e,q) in enumerate(zip(tail,m['jobs'])):
        r.require(e['request_id']==q['id'] and e['manifest_sha256']==seal
                  and e['execution_segment']==k.SEGMENT,'Renewed request binding mismatch.')
        r.require(x.acceptable(e) or i==len(tail)-1,'Anomaly must be final attempt.')
    source=x.sources(run)
    segments=('two-round-completion-v1','default-output-continuation-v1',k.g.SEGMENT,k.SEGMENT)
    for segment in segments:
        for q in r.read(run/segment/'requests.json'):source[q['id']]=(q,run/segment)
    original={};replacements={segment:[] for segment in segments[1:]};attempts=[]
    for e in state['entries']:
        q,directory=source[e['request_id']]
        r.require(e['fingerprint']==r.digest(q['body']),'Request fingerprint changed.')
        for kind in ('raw','parsed','usage'):
            if e.get(kind+'_digest'):
                r.require(r.digest(r.read(directory/kind/(q['id']+'.json')))==e[kind+'_digest'],'Artifact changed.')
        if q['alias'] not in x.ALIASES:continue
        raw=value=None;issues=list(e.get('issues',[]))
        if e['status']=='returned':
            raw=r.read(directory/'raw'/(q['id']+'.json'));value,parsed=x.parse(raw,q,c)
            issues=list(dict.fromkeys(issues+parsed))
        usable=x.acceptable(e) and isinstance(value,dict) and not(set(issues)-x.WARNINGS)
        o={'request_id':q['id'],'usable':usable,'value':value,'status':e['status'],'issues':issues,
           'response_digest':r.digest(raw) if raw else None,'submitted_at_utc':e.get('submitted_at_utc'),
           'returned_at_utc':e.get('returned_at_utc')}
        if q['round'] in (1,2):original[(q['case_id'],q['alias'],q['round'])]=o
        elif directory.name in replacements:
            if usable:replacements[directory.name].append((q,o))
            if directory.name==k.SEGMENT:attempts.append((q,o))
    current=original
    for segment in segments[1:]:current=updated_view(current,replacements[segment])
    cases=[z for z in r.read(run/'cases.json') if z['sampling_type']!='sanity']
    r.require(len(cases)==60,'Expected sixty formal cases.')
    return run,c,m,state,tail,cases,current,attempts


def render():
    run,c,m,state,tail,cases,current,attempts=collect()
    dest=Path('F:/HAIscope/50-实验/人工审核')
    documents={name:(dest/name).read_text(encoding='utf-8') for name in r.read(dest/'.generated-review.json')}
    usable=sum(o['usable'] for q,o in attempts)
    review=None
    if usable:
        review=r.read(run/k.SEGMENT/'assistant-analysis.json')
        validate_review(review,current,c['labels']['SocialTC'])
    coverage=g.coverage(cases,current);stats=v.metrics(cases,current)
    changed={a:sum(v.pair(current.get((z['id'],a,1)),current.get((z['id'],a,2)))['label_changed'] is True
                   for z in cases) for a in v.ALIASES}
    cost=sum((r.number(e['cost_cny']) for e in tail if e.get('cost_cny') is not None),Decimal(0))
    pending=sum((r.number(e['reserve_cny']) for e in tail if e.get('cost_cny') is None),Decimal(0))
    complete=len(tail)==2 and usable==2
    status='两份Kimi新答案均合法返回，三模型60题各有两份可用答案。' if complete else '本次取得'+str(usable)+'份合法Kimi答案；缺口尚未全部补齐。'
    stopped_note=''
    if tail and not k.x.acceptable(tail[-1]):
        e=tail[-1]
        stopped_note='最后一次请求状态为'+e['status']+'，质量标记为'+', '.join(e.get('issues',[]))+'；执行器已停止，不自动重试。'
        if 'transport_failure' in e.get('issues',[]):
            error=r.read(run/k.SEGMENT/'errors'/(e['request_id']+'.json'))
            if error.get('type')=='timeout':
                stopped_note+=' 本次连接读取等待设置为'+str(m['transport_timeout_seconds'])+'秒，最终超时。'
            stopped_note+=' 未取得该请求的合法答案及可用usage，实际执行与结算未知。'
    lines=[MARKER,'','**'+status+'**','',stopped_note,'','| 模型 | 当前两份可用答案 | 标签自变 |',
           '| --- | ---: | ---: |']
    for a in v.ALIASES:lines.append('| '+v.NAMES[a]+' | '+str(coverage[a])+'/60 | '+str(changed[a])+'/'+str(coverage[a])+' |')
    lines+=['','当前视图包含明确授权的独立补答、输出参数变化及采集时间差；原相同参数统计保留。新请求省略max_tokens，仍关闭thinking；平台默认限制仍适用。','',
            '本次发送'+str(len(tail))+'/2次，合法'+str(usable)+'份；有可用usage的请求新增估算人民币'+str(cost)+'元（不含未知请求，不能据此认定未扣费），新增未决预留'+str(pending)+'元。旧Qwen/DeepSeek未决预留12.2677998元及上次Kimi超时预留7.272466元均保留，尚未核对实际账单。','',
            '本题状态、历史答案与原因复核范围：[['+v.ROOT_LINK+'/逐题/'+k.CASE+'|'+k.CASE+']]。','',
            '### 当前六答案共同集合（含补答及参数变化）','','| 任务 / 抽样 | 六答案齐全 | 持续有差异 | 差异消失 | 新出现差异 | 持续一致 |',
            '| --- | ---: | ---: | ---: | ---: | ---: |']
    for row in stats['paired_cross']:
        lines.append('| '+row['task']+' / '+('随机' if row['sampling']=='random' else '定向边界')+' | '+' | '.join(str(row[a]) for a in ('six_answer_cases','persistent_disagreement','resolved_disagreement','new_disagreement','stable_agreement'))+' |')
    lines+=['','两次观察不能证明长期稳定；一致不代表正确，分歧不直接证明主观性。随机与定向边界层分别解释，不推广为整个数据集发生率。','']
    overview=documents['README.md']
    r.require(MARKER not in overview,'Renewed review already published; preserve current notes.')
    overview=overview.replace('**最新：Qwen与DeepSeek均60/60题各两份合法答案；Kimi59/60。Kimi补答超时后停止，尚未全齐。**','**最新：'+status+'**')
    overview=overview.replace(g.MARKER,'## 此前补缺停止快照（当前覆盖见上方）',1)
    pos=overview.index('## 此前补缺停止快照')
    overview=overview[:pos]+'\n'.join(lines)+'\n'+overview[pos:]
    rows=overview.splitlines()
    for i,line in enumerate(rows):
        if line.startswith('| [[') and '/'+k.CASE+'\\|' in line:
            parts=line.rsplit('|',2);parts[-2]=' 最新Kimi补答状态见本题页顶部 ';rows[i]='|'.join(parts)
    documents['README.md']='\n'.join(rows)+'\n'
    page=documents['逐题/'+k.CASE+'.md'];pos=page.index('## 原文')
    latest=[MARKER,'','**'+status+'**','',stopped_note,'',
            '| 模型 | 当前比较槽1 | 当前比较槽2 | 标签变化 |','| --- | --- | --- | --- |']
    for a in v.ALIASES:
        first,second=[current.get((k.CASE,a,n)) for n in (1,2)];p=v.pair(first,second)
        latest.append('| '+v.NAMES[a]+' | '+v.cell(v.verdict(first))+' | '+v.cell(v.verdict(second))+' | '+('是' if p['label_changed'] else '否' if p['comparable'] else '不可比')+' |')
    latest+=['','本次计划为两个目标槽各采集一份独立Kimi补答；实际发送与返回状态逐项列于下方。旧截断与超时记录保留在历史部分。','']
    for q in m['jobs']:
        o=next((o for aq,o in attempts if aq['id']==q['id']),None)
        part=v.result_lines('kimi',q['round'],o);part[0]='### Kimi · 再次授权补答（目标槽'+str(q['intended_round'])+'）';latest+=part
    if review:
        count=len(review['observed_response_digests'])
        latest+=['### '+str(count)+'份当前合法答案的助手原因复核','',review['assessment'],'',
                 '**助手倾向：** '+review['preferred_label']+'。尚未填写真人confirmed。','']
    else:
        latest+=['### 原因复核范围','',
                 '本次没有新增合法答案；已有四份Qwen/DeepSeek合法答案的分析保留在下方，不从超时或截断推断Kimi标签。','']
    page=page.replace(g.MARKER,'## 此前补缺停止快照（当前结果见顶部）',1)
    documents['逐题/'+k.CASE+'.md']=page[:pos]+'\n'.join(latest)+'\n'+page[pos:]
    summary={'generated_at':r.utcnow(),'complete':complete,'new_calls':len(tail),'usable':usable,
             'unattempted':2-len(tail),'baseline_entries_preserved':len(m['baseline_entries']),
             'coverage':coverage,'current_slot_label_changes':changed,'metrics':stats,
             'estimated_cost_cny':str(cost),'new_unresolved_reserve_cny':str(pending),
             'reviewed_cases':int(review is not None),'historical_unknowns_reconciled':False}
    v.publish(dest,documents);r.atomic(run/k.SEGMENT/'review-summary.json',summary)
    return summary


if __name__=='__main__':print(json.dumps(render(),ensure_ascii=True,indent=2))
