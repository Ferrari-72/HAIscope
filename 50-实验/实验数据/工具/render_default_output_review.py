"""Append changed-output-policy results without replacing original R2 evidence."""
import importlib.util
import json
from decimal import Decimal
from pathlib import Path

s=importlib.util.spec_from_file_location('supplement_source',Path(__file__).with_name('default_output_continuation.py'))
d=importlib.util.module_from_spec(s);s.loader.exec_module(d)
s=importlib.util.spec_from_file_location('review_source',Path(__file__).with_name('render_two_round_review.py'))
v=importlib.util.module_from_spec(s);s.loader.exec_module(v)
r=d.r


def section(first,second):
    p=v.pair(first,second)
    lines=['## 取消客户端长度上限后的补充结果','','> [!info] 参数改变',
           '> 本次不发送max_tokens，采用供应商默认值；仍关闭thinking。原R2及其截断记录保留，上方原两轮表不被覆盖。', '',
           '| 比较 | Kimi R1 | 本次补充 | 标签变化 |','| --- | --- | --- | --- |',
           '| 输出参数不同 | '+v.cell(v.verdict(first))+' | '+v.cell(v.verdict(second))+' | '+
           ('是' if p['label_changed'] else '否' if p['comparable'] else '不可比')+' |','',
           '该比较含输出参数变化，不能全部解释为相同参数下的自然自变。','']
    answer=v.result_lines('kimi',4,second)
    answer[0]='### Kimi · 本次补充（原目标R2）'
    lines+=answer
    return '\n'.join(lines)


def render():
    run=r.active_path(r.DEFAULT_RUN);dest=Path('F:/HAIscope/50-实验/人工审核')
    x=d.runner();c,m,seal=x.load(run)
    _,_,state=x.guard(run,seal,r.ledger(c)['entries'])
    tail=state['entries'][len(m['baseline_entries']):]
    r.require(len(tail)==8 and all(x.acceptable(e) for e in tail),'Eight complete legal results required.')
    cases={a['id']:a for a in r.read(run/'cases.json')}
    source=x.sources(run);seen={e['request_id']:e for e in state['entries']}
    analysis_path=run/d.SEGMENT/'socialtc-default-output-analysis.json'
    analyses={a['case_id']:a for a in r.read(analysis_path)} if analysis_path.exists() else {}
    documents={};changes=0;max_output=0
    for e,q in zip(tail,m['jobs']):
        cid=q['case_id'];raw=r.read(run/d.SEGMENT/'raw'/(q['id']+'.json'))
        value,issues=x.parse(raw,q,c)
        r.require(isinstance(value,dict) and not(set(issues)-x.WARNINGS),'Invalid supplemental answer.')
        second={'usable':True,'value':value,'status':e['status'],'request_id':q['id'],'issues':e.get('issues',[]),
                'submitted_at_utc':e['submitted_at_utc'],'returned_at_utc':e['returned_at_utc']}
        rid=cid+'--kimi--r1';rq,directory=source[rid];oldraw=r.read(directory/'raw'/(rid+'.json'))
        first_value,first_issues=x.parse(oldraw,rq,c)
        first={'usable':x.acceptable(seen[rid]) and not(set(first_issues)-x.WARNINGS),'value':first_value}
        changes+=int(v.pair(first,second)['label_changed'] is True)
        max_output=max(max_output,raw['usage']['completion_tokens'])
        name='逐题/'+cid+'.md';text=(dest/name).read_text(encoding='utf-8')
        marker='## 取消客户端长度上限后的补充结果'
        if marker in text:text=text.split(marker)[0].rstrip()+'\n'
        text+='\n'+section(first,second)
        a=analyses.get(cid)
        if a:
            expected={rid:r.digest(oldraw),q['id']:r.digest(raw)}
            r.require(a['observed_response_digests']==expected,'Supplement analysis response mismatch.')
            r.require(isinstance(a.get('assessment'),str) and a['assessment'].strip(),'Missing assessment.')
            r.require(a.get('preferred_label') is None or a['preferred_label'] in c['labels']['SocialTC'],'Invalid analysis label.')
            text+='\n### 本次补充的助手原因复核\n\n'+a['assessment']+'\n\n**状态：** '+a['status']+'；**倾向标签：** '+str(a['preferred_label'] or '多解待定')+'。\n'
        else:text+='\n本次补充理由尚待助手逐条复核；上方原分析观察范围保持原有快照。\n'
        documents[name]=text
    total=sum((r.number(e['cost_cny']) for e in tail),Decimal(0))
    summary={'generated_at':r.utcnow(),'complete':True,'new_calls':8,'usable':8,'changed_policy_pairs':8,
             'changed_policy_label_changes':changes,'max_completion_tokens':max_output,'estimated_cost_cny':str(total),
             'analysis_count':len(analyses),'prefix_entries_preserved':len(m['baseline_entries']),
             'combined_available_pairs':{'qwen':59,'deepseek':59,'kimi':59},'original_kimi_same_parameters_pairs':51}
    overview=(dest/'README.md').read_text(encoding='utf-8')
    marker='## 最新状态：取消客户端长度上限后的续跑'
    if marker in overview:
        prefix,suffix=overview.split(marker,1)
        snapshot='## 原2048上限阶段'
        overview=prefix+(snapshot+suffix.split(snapshot,1)[1] if snapshot in suffix else '')
    overview=overview.replace('**补测因新异常停止；以下为已保存结果，未自动重试。**',
                              '**后续8条已按用户授权全部完成。下方原统计保留原参数快照；最新覆盖与参数变化见文末。**')
    overview=overview.replace('## 测到哪一步','## 原2048上限阶段的统计快照（最新覆盖见文末）')
    overview+='\n'+marker+'\n\n**本次8/8条全部合法返回，待执行请求0条。** 包括SocialTC-0371截断后的授权重测及7条此前未发送题。\n\n'
    overview+='| 模型 | 具备两次可用回答 | 参数说明 |\n| --- | ---: | --- |\n| Qwen | 59/60 | 原参数 |\n| DeepSeek | 59/60 | 原参数 |\n| Kimi | 59/60 | 51题原参数；8题补充回答省略max_tokens |\n\n'
    overview+='其中8题参数发生改变，'+str(changes)+'题补充标签与R1不同；不并入上方相同参数的自变分母。原截断raw及旧R2保留。平台默认最大输出未公开，因此不能称供应商无限输出。\n\n'
    overview+='本段新增估算人民币'+str(total)+'元（非结算账单）；最大实际输出'+str(max_output)+' tokens。'+str(len(analyses))+'/8题补充理由已复核。\n\n'
    overview+='**仍保留3处历史缺口：** Qwen/ToxiCN-1106原R1未知、DeepSeek/SocialTC-1345原R2未决、Kimi/SocialTC-0072原R1截断。本次不重发未知请求，亦不把旧失败改成成功。\n\n'
    overview+='本段题目：'+ '、'.join('[['+v.ROOT_LINK+'/逐题/'+q['case_id']+'|'+q['case_id']+']]' for q in m['jobs'])+'。\n'
    overview=overview.replace('最新覆盖与参数变化见文末','最新覆盖与参数变化见下方最新状态')
    overview=overview.replace('不并入上方相同参数的自变分母','不并入原参数阶段的自变分母')
    overview=overview.replace('> [!warning] 本次停止点','> [!warning] 历史停止点（随后已获授权续跑，见上方最新状态）')
    overview=overview.replace('。不把截断片段作为标签；不重试或改编号。','。截断片段不作标签；后来按用户新授权改变输出参数重测，原失败不删除。')
    before,latest=overview.split(marker,1)
    heading='## 原2048上限阶段的统计快照（最新覆盖见文末）'
    before=before.replace(heading,'## 原2048上限阶段的统计快照（不是最新覆盖）')
    insert=before.index('## 原2048上限阶段')
    overview=before[:insert]+marker+latest+'\n'+before[insert:]
    documents['README.md']=overview
    # Validate every previous generated note before updating; retain tracking for untouched pages.
    index=dest/'.generated-review.json';tracked=r.read(index)
    for name,digest in tracked.items():
        r.require((dest/name).exists() and r.sha(dest/name)==digest,'Human edit preserved: '+name)
    for name in tracked:
        documents.setdefault(name,(dest/name).read_text(encoding='utf-8'))
    v.publish(dest,documents)
    r.atomic(run/d.SEGMENT/'review-summary.json',summary)
    return summary


if __name__=='__main__':
    print(json.dumps(render(),ensure_ascii=True,indent=2))
