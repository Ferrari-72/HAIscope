"""Publish available gap answers and any stop, without rewriting old snapshots."""
import copy
import importlib.util
import json
from decimal import Decimal
from pathlib import Path

s=importlib.util.spec_from_file_location('gap_source',Path(__file__).with_name('authorized_gap_completion.py'))
g=importlib.util.module_from_spec(s);s.loader.exec_module(g)
s=importlib.util.spec_from_file_location('gap_notes',Path(__file__).with_name('render_two_round_review.py'))
v=importlib.util.module_from_spec(s);s.loader.exec_module(v)
r=g.r
MARKER='## 最新补缺状态：独立补答与停止记录'


def overlay(original,replacements):
    result=copy.deepcopy(original)
    for q,o in replacements:
        key=(q['case_id'],q['alias'],q['intended_round'])
        if result.get(key,{}).get('usable') or not o.get('usable'):
            raise ValueError('Replacement must fill a missing legal slot, never replace a usable answer.')
        result[key]=copy.deepcopy(o)
    return result


def coverage(cases,observations):
    return {alias:sum(v.pair(observations.get((z['id'],alias,1)),observations.get((z['id'],alias,2)))['comparable']
                      for z in cases) for alias in v.ALIASES}


def collect():
    run=r.active_path(r.DEFAULT_RUN);x=g.runner();c,m,seal=x.load(run);state=r.ledger(c)
    n=len(m['baseline_entries']);tail=state['entries'][n:]
    r.require(state['entries'][:n]==m['baseline_entries'] and
              {k:a for k,a in state.items() if k!='entries'}==m['baseline_metadata'],'Historical ledger changed.')
    r.require(len(tail)<=len(m['jobs']),'Unexpected gap tail.')
    for i,(e,q) in enumerate(zip(tail,m['jobs'])):
        r.require(e['request_id']==q['id'] and e['fingerprint']==r.digest(q['body'])
                  and e['manifest_sha256']==seal and e['execution_segment']==g.SEGMENT,'Gap binding mismatch.')
        r.require(x.acceptable(e) or i==len(tail)-1,'Anomaly must be final attempt.')
        for kind in ('raw','usage','parsed'):
            if e.get(kind+'_digest'):
                r.require(r.digest(r.read(run/g.SEGMENT/kind/(q['id']+'.json')))==e[kind+'_digest'],'Gap artifact changed.')
    source=x.sources(run)
    for segment in ('two-round-completion-v1','default-output-continuation-v1',g.SEGMENT):
        for q in r.read(run/segment/'requests.json'):source[q['id']]=(q,run/segment)
    original={};defaults=[];new=[];attempts=[]
    for e in state['entries']:
        q,directory=source[e['request_id']]
        if q['alias'] not in x.ALIASES:continue
        r.require(e['fingerprint']==r.digest(q['body']),'Historical request mismatch.')
        raw=None;value=None;issues=list(e.get('issues',[]))
        if e['status']=='returned':
            raw=r.read(directory/'raw'/(q['id']+'.json'))
            if e.get('raw_digest'):r.require(r.digest(raw)==e['raw_digest'],'Historical raw mismatch.')
            value,parsed=x.parse(raw,q,c);issues=list(dict.fromkeys(issues+parsed))
        usable=x.acceptable(e) and isinstance(value,dict) and not(set(issues)-x.WARNINGS)
        o={'request_id':q['id'],'usable':usable,'value':value,'status':e['status'],'issues':issues,
           'response_digest':r.digest(raw) if raw else None,'submitted_at_utc':e.get('submitted_at_utc'),
           'returned_at_utc':e.get('returned_at_utc')}
        if q['round'] in (1,2):original[(q['case_id'],q['alias'],q['round'])]=o
        elif directory.name=='default-output-continuation-v1':defaults.append((q,o))
        elif directory.name==g.SEGMENT:
            attempts.append((q,o))
            if usable:new.append((q,o))
    current=overlay(overlay(original,defaults),new)
    cases=[a for a in r.read(run/'cases.json') if a['sampling_type']!='sanity']
    r.require(len(cases)==60,'Unexpected formal inventory.')
    return run,c,m,state,tail,cases,original,current,new,attempts


def render():
    run,c,m,state,tail,cases,original,current,new,attempts=collect()
    dest=Path('F:/HAIscope/50-实验/人工审核')
    analyses=r.read(run/g.SEGMENT/'assistant-analysis.json')
    r.require(set(analyses)=={q['case_id'] for q,o in new},'Each newly usable case must be reviewed.')
    documents={name:(dest/name).read_text(encoding='utf-8') for name in r.read(dest/'.generated-review.json')}
    for cid in {q['case_id'] for q in m['jobs']}:
        text=documents['逐题/'+cid+'.md']
        if MARKER in text:text=text.split(MARKER)[0].rstrip()+'\n'
        text=text.replace('## 两轮先看表','## 原两轮历史快照（最新补答见下方）').replace('## 助手原因分析','## 补答前的助手分析（保留历史观察范围）')
        lines=[MARKER,'','旧unknown/submitted及截断记录不改状态、不释放预留。本次是用户明确要求补齐后的新独立请求，不是恢复出的旧响应；省略max_tokens，平台默认仍有限制。','',
               '| 模型 | 当前比较槽1 | 当前比较槽2 | 标签变化 |','| --- | --- | --- | --- |']
        for alias in v.ALIASES:
            a1,a2=[current.get((cid,alias,n)) for n in (1,2)];p=v.pair(a1,a2)
            lines.append('| '+v.NAMES[alias]+' | '+v.cell(v.verdict(a1))+' | '+v.cell(v.verdict(a2))+' | '+('是' if p['label_changed'] else '否' if p['comparable'] else '不可比')+' |')
        lines+=['','该表为明确补答后的覆盖视图，不改写原相同参数两轮统计；含参数变化及采集时间差。','']
        for q in m['jobs']:
            if q['case_id']!=cid:continue
            o=next((o for aq,o in attempts if aq['id']==q['id']),None)
            part=v.result_lines(q['alias'],q['round'],o)
            part[0]='### '+v.NAMES[q['alias']]+' · 本次补答（目标槽'+str(q['intended_round'])+'）'
            lines+=part
            if o and not o['usable']:lines+=['本次补答未取得合法结果，隔离保留，不自动重试；其后的计划请求未发送。','']
        if cid in analyses:
            a=analyses[cid]
            expected={o['request_id']:o['response_digest'] for (case,alias,n),o in current.items() if case==cid and o['usable']}
            r.require(a['observed_response_digests']==expected,'Analysis response binding mismatch.')
            r.require(a.get('assessment') and a.get('preferred_label') in c['labels'][next(z['task'] for z in cases if z['id']==cid)],'Invalid analysis.')
            lines+=['### 补答后的助手原因复核','',a['assessment'],'','**助手倾向：** '+a['preferred_label']+'。非真人confirmed，不以一致代替正确。','']
        else:lines+=['### 原因复核范围','没有新增合法答案，不从超时或旧截断推断标签；上方四份合法答案的原分析保留。','']
        documents['逐题/'+cid+'.md']=text+'\n'+'\n'.join(lines)
    stats=v.metrics(cases,current);covered=coverage(cases,current)
    changed={alias:sum(v.pair(current.get((z['id'],alias,1)),current.get((z['id'],alias,2)))['label_changed'] is True for z in cases) for alias in v.ALIASES}
    cost=sum((r.number(e['cost_cny']) for e in tail if e.get('cost_cny') is not None),Decimal(0))
    pending=sum((r.number(e['reserve_cny']) for e in tail if e.get('cost_cny') is None),Decimal(0))
    summary={'generated_at':r.utcnow(),'planned':5,'new_attempts':len(tail),'usable':len(new),'unattempted':5-len(tail),
             'historical_prefix_preserved':472,'coverage':covered,'current_slot_label_changes':changed,
             'metrics_with_explicit_replacements':stats,'estimated_known_cost_cny':str(cost),'new_unresolved_reserve_cny':str(pending),
             'reviewed_cases':len(analyses),'historical_unknowns_reconciled':False,'old_unknown_reserves_retained':True}
    latest=[MARKER,'','**本次3份合法补答已保存；第4次Kimi请求超时，执行器已停止，第5份未发送。尚未全部补齐。**','',
            '| 模型 | 当前两份可用答案 | 补缺结果 |','| --- | ---: | --- |',
            '| Qwen | '+str(covered['qwen'])+'/60 | 1106两份新补答合法，缺口已补 |',
            '| DeepSeek | '+str(covered['deepseek'])+'/60 | 1345槽2补答合法，缺口已补 |',
            '| Kimi | '+str(covered['kimi'])+'/60 | 0072新槽1超时未知，新槽2未发送，仍缺两份合法答案 |','',
            '**输出参数：** 新请求不发送max_tokens，仍关闭thinking；平台默认不等于无限。Qwen/DeepSeek新补答以及先前8份Kimi续答不混入原相同参数统计。','',
            '**旧未决仍未对账：** Qwen旧1106 R1 unknown、DeepSeek旧1345 R2 submitted仍可能执行/计费，两笔旧预留12.2677998元保留。Kimi此次超时亦可能已执行/计费，新预留'+str(pending)+'元保留；不自动重试，不把unknown改成成功或失败。','',
            '本段已知新增估算费用'+str(cost)+'元（不含超时未知请求结算，非账单）。成功补答2/2题均已按六份当前合法答案完成原因复核。','',
            '当前补答视图标签变化：Qwen '+str(changed['qwen'])+'/'+str(covered['qwen'])+'、DeepSeek '+str(changed['deepseek'])+'/'+str(covered['deepseek'])+'、Kimi '+str(changed['kimi'])+'/'+str(covered['kimi'])+'；含参数改变和时间差，**不替代下方原参数统计**。','',
            '补答和原因：'+ '、'.join('[['+v.ROOT_LINK+'/逐题/'+cid+'|'+cid+']]' for cid in analyses)+'；剩余缺口：[['+v.ROOT_LINK+'/逐题/SocialTC-0072|SocialTC-0072]]。','',
            '**本次理由质量发现：** Qwen/1106两份均无毒，但第一份把转述/谴责歧视一律豁免为无毒，误述冻结指南；第二份未用该条。标签一致不能掩盖规则错误，逐题页已解释。','',
            '### 当前六答案共同集合（含明确补答及参数改变）','',
            '| 任务 / 抽样 | 六答案齐全 | 持续有差异 | 差异消失 | 新出现差异 | 持续一致 |','| --- | ---: | ---: | ---: | ---: | ---: |']
    for row in stats['paired_cross']:
        latest.append('| '+row['task']+' / '+('随机' if row['sampling']=='random' else '定向边界')+' | '+' | '.join(str(row[k]) for k in ('six_answer_cases','persistent_disagreement','resolved_disagreement','new_disagreement','stable_agreement'))+' |')
    cohort=stats['paired_cross']
    latest+=['','当前'+str(sum(a['six_answer_cases'] for a in cohort))+'题六答案合法：'+str(sum(a['persistent_disagreement'] for a in cohort))+'题持续分歧、'+str(sum(a['new_disagreement'] for a in cohort))+'题新出现分歧、'+str(sum(a['resolved_disagreement'] for a in cohort))+'题差异消失、'+str(sum(a['stable_agreement'] for a in cohort))+'题持续一致。该共同集合含参数变化，不与原49题同参数快照直接相减，也不代表数据集总体比例。','',
             '### 下方为此前阶段快照','']
    overview=documents['README.md']
    if MARKER in overview:
        before,after=overview.split(MARKER,1);overview=before+after.split('### 下方为此前阶段快照',1)[1].lstrip()
    overview=overview.replace('**后续8条已按用户授权全部完成。下方原统计保留原参数快照；最新覆盖与参数变化见下方最新状态。**',
                              '**最新：Qwen与DeepSeek均60/60题各两份合法答案；Kimi59/60。Kimi补答超时后停止，尚未全齐。**')
    overview=overview.replace('## 最新状态：取消客户端长度上限后的续跑','## 此前8条续跑快照（不是最新覆盖）')
    overview=overview.replace('**仍保留3处历史缺口：**','**当时的3处历史缺口（当前补缺状态见上方）：**')
    overview=overview.replace('**保留的历史缺口：**','**原参数阶段的历史缺口（当前补缺状态见上方）：**')
    overview=overview.replace('SocialTC随机层Kimi仅1题两轮齐全，不能据此估计其总体稳定性。','原2048参数快照中SocialTC随机层Kimi仅1题两轮齐全；后续补答参数改变，不能混称原条件总体稳定性。')
    for cid in analyses:
        rows=overview.splitlines()
        for i,line in enumerate(rows):
            if line.startswith('| [[') and '/'+cid+'\\|' in line:
                parts=line.rsplit('|',2);parts[-2]=' 历史缺口已独立补答；见页末最新答案与复核 ';rows[i]='|'.join(parts)
        overview='\n'.join(rows)+'\n'
    pos=overview.index('## 此前8条续跑快照')
    documents['README.md']=overview[:pos]+'\n'.join(latest)+'\n'+overview[pos:]
    v.publish(dest,documents);r.atomic(run/g.SEGMENT/'review-summary.json',summary)
    return summary


if __name__=='__main__':print(json.dumps(render(),ensure_ascii=True,indent=2))
