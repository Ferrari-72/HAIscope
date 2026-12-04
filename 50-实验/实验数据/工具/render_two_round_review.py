"""Render original-sixty R1/R2 comparisons without keys, network, or references.
Assistant analyses remain separately attributed; original human records untouched.
"""
import argparse
import copy
import html
import importlib.util
import json
import re
from collections import Counter
from decimal import Decimal
from pathlib import Path

_spec = importlib.util.spec_from_file_location('two_round_source', Path(__file__).with_name('complete_two_rounds.py'))
x = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(x)
r = x.r
ALIASES = x.ALIASES
NAMES = {'qwen':'Qwen', 'deepseek':'DeepSeek', 'kimi':'Kimi'}
ROOT_LINK = '50-实验/人工审核'
TASK_NAMES = {'SocialTC':'知识类型分类', 'ToxiCN':'二元毒性分类'}


def rate(n, d):
    return {'numerator':n, 'denominator':d, 'fraction':n/d if d else None}


def cell(value):
    return str(value).replace('|', '\\|').replace('\r', '').replace('\n', '<br>')


def pair(first, second):
    if not first or not second or not first['usable'] or not second['usable']:
        return {'comparable':False, 'label_changed':None, 'reason_text_changed':None, 'evidence_changed':None}
    a, b = first['value'], second['value']
    return {'comparable':True, 'label_changed':a['label'] != b['label'],
            'reason_text_changed':a.get('reason') != b.get('reason'),
            'evidence_changed':a.get('evidence') != b.get('evidence')}


def cross_disagreement(group):
    labels = [o['value']['label'] for o in group.values() if o and o['usable']]
    return len(labels) >= 2 and len(set(labels)) > 1


def metrics(cases, observations):
    own, cross = [], []
    for task in r.TASKS:
        for sampling in ('random', 'boundary'):
            group = [case for case in cases if case['task']==task and case['sampling_type']==sampling]
            for alias in ALIASES:
                pairs = [pair(observations.get((case['id'], alias, 1)),
                              observations.get((case['id'], alias, 2))) for case in group]
                comparable = [p for p in pairs if p['comparable']]
                own.append({'task':task, 'sampling':sampling, 'cases':len(group), 'model':alias,
                            'paired':len(comparable), 'changed':sum(p['label_changed'] for p in comparable),
                            'reason_text_changed':sum(p['reason_text_changed'] for p in comparable),
                            'evidence_changed':sum(p['evidence_changed'] for p in comparable)})
            for n in (1, 2):
                triples = [[observations.get((case['id'], alias, n)) for alias in ALIASES] for case in group]
                complete = [t for t in triples if all(o and o['usable'] for o in t)]
                cross.append({'task':task, 'sampling':sampling, 'round':n, 'cases':len(group),
                              'complete_triples':len(complete),
                              'disagreeing_triples':sum(len({o['value']['label'] for o in t})>1 for t in complete),
                              'incomplete_triples':len(group)-len(complete)})
    paired_cross = []
    for task in r.TASKS:
        for sampling in ('random', 'boundary'):
            group = [case for case in cases if case['task']==task and case['sampling_type']==sampling]
            cohort = [case for case in group if all(
                observations.get((case['id'], alias, n))
                and observations[(case['id'], alias, n)]['usable']
                for alias in ALIASES for n in (1, 2))]
            states = {}
            for case in cohort:
                states[case['id']] = tuple(cross_disagreement(
                    {alias:observations[(case['id'], alias, n)] for alias in ALIASES}) for n in (1, 2))
            paired_cross.append({'task':task, 'sampling':sampling, 'six_answer_cases':len(cohort),
                                 'persistent_disagreement':sum(a and b for a,b in states.values()),
                                 'resolved_disagreement':sum(a and not b for a,b in states.values()),
                                 'new_disagreement':sum(not a and b for a,b in states.values()),
                                 'stable_agreement':sum(not a and not b for a,b in states.values())})
    return {'self':own, 'cross':cross, 'paired_cross':paired_cross}


def validate_analysis(case, analysis, guide):
    if analysis.get('case_id') != case['id']:
        raise ValueError('Analysis ID mismatch.')
    if not all(isinstance(e, str) and e and e in case['text'] for e in analysis.get('text_evidence', [])):
        raise ValueError('Assistant evidence must be verbatim: '+case['id'])
    headings={match.group(1).strip() for match in re.finditer(r'^#{1,6}\s+(.+?)\s*#*$',guide,re.MULTILINE)}
    if not all(isinstance(section, str) and section in headings for section in analysis.get('guide_sections', [])):
        raise ValueError('Unknown guide section: '+case['id'])
    for field in ('assessment','status','guidance','exceptions','confidence'):
        if not isinstance(analysis.get(field), str) or not analysis[field].strip():
            raise ValueError('Missing analysis field '+field+': '+case['id'])
    label=analysis.get('preferred_label')
    if 'preferred_label' not in analysis or (label is not None and (not isinstance(label,str) or not label.strip())):
        raise ValueError('Invalid preferred label: '+case['id'])
    if label is None and analysis['status'] != '多解待定':
        raise ValueError('Null label requires undecided status: '+case['id'])
    for field in ('text_evidence','guide_sections','cause_types','observed_request_ids'):
        if not isinstance(analysis.get(field),list) or not all(isinstance(v,str) and v.strip() for v in analysis[field]):
            raise ValueError('Invalid analysis list '+field+': '+case['id'])
    if not analysis['text_evidence'] or not analysis['guide_sections'] or not analysis['cause_types']:
        raise ValueError('Missing evidence, guide or cause: '+case['id'])
    if not isinstance(analysis.get('observed_response_digests'),dict):
        raise ValueError('Missing response bindings: '+case['id'])


def validate_observed(analysis, observations):
    available={o['request_id']:o for (cid,alias,n),o in observations.items()
               if cid==analysis['case_id'] and o['usable']}
    ids=analysis['observed_request_ids']
    bindings=analysis['observed_response_digests']
    if len(ids)!=len(set(ids)) or set(ids)!=set(bindings):
        raise ValueError('Invalid observed response set: '+analysis['case_id'])
    for rid in ids:
        if rid not in available or bindings[rid]!=available[rid]['response_digest']:
            raise ValueError('Observed response binding mismatch: '+rid)


def publish(destination, documents):
    """Preserve the previous generation; never silently erase subsequent edits."""
    index=destination/'.generated-review.json'
    previous=r.read(index) if index.exists() else {}
    for name,digest in previous.items():
        path=destination/name
        if not path.exists() or r.sha(path)!=digest:
            raise ValueError('Generated note edited; preserve human changes: '+name)
    existing=[name for name in documents if (destination/name).exists()]
    if existing:
        backup=destination/'.review-backups'/r.utcnow().replace(':','-')
        for name in existing:
            path=backup/name;path.parent.mkdir(parents=True,exist_ok=True)
            path.write_bytes((destination/name).read_bytes())
    for name,text in documents.items():
        path=destination/name;path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text(text,encoding='utf-8')
    r.atomic(index,{name:r.sha(destination/name) for name in documents})


def collect(run):
    c, m, seal = x.load(run)
    r.package(run)
    source = x.sources(run)
    for q in r.read(x.out(run)/'requests.json'):
        source[q['id']] = (q, x.out(run))
    state = r.ledger(c)
    m = r.read(x.out(run)/'manifest.json')
    r.require(state['entries'][:len(m['baseline_entries'])] == m['baseline_entries'], 'Historical prefix mismatch.')
    r.require({k:v for k,v in state.items() if k!='entries'}==m['baseline_metadata'], 'Ledger metadata mismatch.')
    tail=state['entries'][len(m['baseline_entries']):]
    r.require(len(tail)<=len(m['jobs']), 'Unexpected execution tail.')
    for e,q in zip(tail,m['jobs']):
        r.require(e['request_id']==q['id'] and e.get('fingerprint')==r.digest(q['body'])
                  and e.get('manifest_sha256')==seal and e.get('execution_segment')==x.SEGMENT,
                  'Response/request binding mismatch.')
        for kind in ('raw','usage','parsed'):
            if e.get(kind+'_digest'):
                payload=r.read(x.out(run)/kind/(q['id']+'.json'))
                r.require(r.digest(payload)==e[kind+'_digest'],'Artifact mismatch.')
    observations = {}
    for e in state['entries']:
        q, directory = source[e['request_id']]
        if q['alias'] not in ALIASES:
            continue
        r.require(e['fingerprint']==r.digest(q['body']), 'Historical request binding mismatch.')
        value, issues = None, list(e.get('issues', []))
        response_digest=None
        if e['status']=='returned':
            raw = r.read(directory/'raw'/(q['id']+'.json'))
            response_digest=r.digest(raw)
            if e.get('raw_digest'):
                r.require(r.digest(raw)==e['raw_digest'], 'Raw digest mismatch: '+q['id'])
            value, parsed_issues = x.parse(raw, q, c)
            issues = list(dict.fromkeys(issues+parsed_issues))
        usable = (x.acceptable(e) and isinstance(value, dict)
                  and value.get('label') in c['labels'][q['task']]
                  and not (set(issues)-x.WARNINGS))
        observations[(q['case_id'], q['alias'], q['round'])] = {
            'request_id':q['id'], 'response_digest':response_digest, 'round':q['round'], 'status':e['status'], 'usable':usable,
            'value':value, 'issues':issues, 'cost_cny':e.get('cost_cny'),
            'submitted_at_utc':e.get('submitted_at_utc'), 'returned_at_utc':e.get('returned_at_utc'),
            'source':directory.relative_to(run).as_posix()+'/'+q['id'] if directory!=run else 'original/'+q['id'],
            'raw_file':(directory/'raw'/(q['id']+'.json')).relative_to(run).as_posix() if e['status']=='returned' else None}
    cases = [case for case in r.read(run/'cases.json') if case['sampling_type']!='sanity']
    r.require(len(cases)==60 and Counter(case['task'] for case in cases)==Counter(SocialTC=30,ToxiCN=30), 'Expected original sixty cases.')
    return cases, observations, state, m


def flags(case, observations):
    reasons = []
    for alias in ALIASES:
        p = pair(observations.get((case['id'],alias,1)), observations.get((case['id'],alias,2)))
        if not p['comparable']:
            reasons.append(NAMES[alias]+'轮次缺口')
        elif p['label_changed']:
            reasons.append(NAMES[alias]+'自身改标签')
    for n in (1,2):
        if cross_disagreement({alias:observations.get((case['id'],alias,n)) for alias in ALIASES}):
            reasons.append('R'+str(n)+'模型间差异')
    if any(o['issues'] for (cid,alias,n),o in observations.items() if cid==case['id'] and n in (1,2)):
        reasons.append('输出/证据问题')
    return reasons


def verdict(o):
    if not o:
        return '未发送'
    if not o['usable']:
        if o['status'] in {'unknown','submitted'}:
            return '未知/未决'
        return '返回无合法结果'
    return o['value']['label']


def literal(text):
    value=html.escape(str(text),quote=True)
    for char in '\\`*_{}[]()#+-.!|~$':
        value=value.replace(char,'&#'+str(ord(char))+';')
    return value


def quote(text):
    return '\n'.join('> '+literal(line) for line in str(text).splitlines())


def result_lines(alias, n, o):
    lines = ['### '+NAMES[alias]+' · R'+str(n), '']
    if not o:
        return lines+['此轮未发送；不计为同意或不同意。', '']
    lines.extend(['请求：`'+o['request_id']+'`。状态：'+o['status']+'；用于标签比较：'+('是' if o['usable'] else '否')+'。',
                  '采集：`'+str(o.get('submitted_at_utc'))+'` → `'+str(o.get('returned_at_utc'))+'`。', ''])
    if isinstance(o['value'],dict):
        lines.extend(['**标签：'+literal(o['value'].get('label','缺失'))+'**', '', '**理由**', '',
                      quote(o['value'].get('reason','缺失')), '', '**模型提供的证据**', ''])
        evidence = o['value'].get('evidence')
        if isinstance(evidence,list):
            for e in evidence:
                lines.extend([quote(e),''])
        else:
            lines.extend(['证据结构无效。', ''])
        if 'target' in o['value']:
            lines.extend(['攻击对象字段：', '', quote(o['value']['target']), ''])
    elif o['status']=='returned':
        lines.extend(['返回未解析为合法JSON对象；截断或格式问题已保留，不从残片推断标签。', ''])
    if o['issues']:
        lines.extend(['**质量标记：** '+', '.join('`'+i+'`' for i in o['issues'])+'。`non_verbatim_evidence`表示至少一段证据不与原文逐字匹配，不能当作直接引文。', ''])
    return lines


def render_case(case, observations, analysis, cases, run):
    cid = case['id']
    index = next(i for i,item in enumerate(cases) if item['id']==cid)
    nav = ['[[50-实验/人工审核/README|返回60题总览]]']
    if index:
        nav.append('[['+ROOT_LINK+'/逐题/'+cases[index-1]['id']+'|上一题]]')
    if index+1<len(cases):
        nav.append('[['+ROOT_LINK+'/逐题/'+cases[index+1]['id']+'|下一题]]')
    guide_base = '50-实验/实验数据/'+run.name+'/guides/'+case['task']
    lines = ['---', 'title: '+cid+'｜三模型两轮与原因分析', 'tags: [实验/人工审核/两轮对照]', '---', '',
             '# '+cid, '', ' · '.join(nav), '',
             case['task']+' · '+('随机抽样题' if case['sampling_type']=='random' else '定向边界候选题')+
             ' · [['+guide_base+'|本题冻结完整指南]]', '',
             '> [!info] 阅读身份', '> 本页含模型答案与助手分析，阅读后视为答案暴露。助手判断未填写或替代任何本人confirmed字段；不以多数票裁决。', '',
             '## 原文', '', quote(case['text']), '', '## 两轮先看表', '',
             '| 模型 | R1 | R2 | 标签变化 | 理由原文变化 | 证据变化 |', '| --- | --- | --- | --- | --- | --- |']
    for alias in ALIASES:
        a,b = [observations.get((cid,alias,n)) for n in (1,2)]
        p = pair(a,b)
        yesno = lambda value: '是' if value else '否'
        lines.append('| '+' | '.join(map(cell,[NAMES[alias],verdict(a),verdict(b),
                        yesno(p['label_changed']) if p['comparable'] else '不可比',
                        yesno(p['reason_text_changed']) if p['comparable'] else '不可比',
                        yesno(p['evidence_changed']) if p['comparable'] else '不可比']))+' |')
    lines.extend(['', '理由原文变化仅指字符串不同，不等于判据改变。两轮都返回同标签也不能证明判定正确或长期稳定。', '',
                  '## 助手原因分析', ''])
    if analysis:
        label=analysis['preferred_label'] if analysis['preferred_label'] is not None else '未定／多个有依据标签'
        lines.extend(['**判断状态：** '+analysis['status']+'；**支持较强的标签：** '+label+'；**把握：** '+analysis['confidence']+'。', '',
                      analysis['assessment'], '', '**可能原因：** '+ '；'.join(analysis['cause_types'])+'。', '',
                      '**支持判断的原文**', ''])
        for e in analysis['text_evidence']:
            lines.extend([quote(e),''])
        lines.extend(['**对应指南**', ''])
        lines.extend(['- [['+guide_base+'#'+section+'|'+section+']]' for section in analysis['guide_sections']])
        lines.extend(['', '**可尝试的指导及适用范围：** '+analysis['guidance'], '',
                      '**例外、反例或缺失信息：** '+analysis['exceptions'], '',
                      '助手分析实际读取的请求：'+ '、'.join('`'+rid+'`' for rid in analysis.get('observed_request_ids',[]))+'。', ''])
        seen = set(analysis.get('observed_request_ids',[]))
        added = [o['request_id'] for (oid,alias,n),o in observations.items() if oid==cid and n==2 and o['usable']
                 and analysis.get('observed_response_digests',{}).get(o['request_id'])!=o.get('response_digest')]
        if added:
            lines.extend(['> [!note] 后返回第二轮', '> 原因分析形成后又返回以下R2：'+ '、'.join('`'+rid+'`' for rid in added)+'。表格与完整答案已纳入；该段原因判断尚未声称逐条复核这些后返回理由。', ''])
    else:
        lines.extend(['助手证据分析尚在整理；本页先提供真实答案。', ''])
    lines.extend(['## 完整答案与质量问题', ''])
    for alias in ALIASES:
        for n in (1,2):
            lines.extend(result_lines(alias,n,observations.get((cid,alias,n))))
    extra = [(alias,n,o) for (oid,alias,n),o in observations.items() if oid==cid and n>2]
    if extra:
        lines.extend(['## 历史补充轮次（不顶替R2）', '',
                      '这些轮次来自历史分歧题定向复测，选择条件不同；保留原编号，不能择优替换前两轮。', ''])
        for alias,n,o in sorted(extra):
            lines.extend(result_lines(alias,n,o))
    lines.extend(['## 来源', '',
                  '原文、指南和最终回答均来自既有诊断的固定材料；原始请求、响应及账本保留在`50-实验/实验数据/'+run.name+'/`。',
                  '同名型号和相同请求参数不保证服务端权重与路由恒定；非同时采集的时间差是解释自变与模型差异时的限制。', '',
                  ' · '.join(nav), ''])
    return '\n'.join(lines)


def render(run, destination):
    cases, observations, state, manifest = collect(run)
    guides = {task:(run/'guides'/(task+'.md')).read_text(encoding='utf-8') for task in r.TASKS}
    analyses = {}
    for name in ('socialtc-assistant-analysis.json','toxicn-assistant-analysis.json'):
        path = x.out(run)/name
        if path.exists():
            for a in r.read(path):
                r.require(a['case_id'] not in analyses,'Duplicate assistant analysis.')
                analyses[a['case_id']]=a
    formal_ids={case['id'] for case in cases}
    r.require(set(analyses)<=formal_ids,'Assistant analysis outside original sixty.')
    for case in cases:
        if case['id'] in analyses:
            a=analyses[case['id']]
            validate_analysis(case,a,guides[case['task']])
            r.require(a['preferred_label'] is None or a['preferred_label'] in manifest['config']['labels'][case['task']],
                      'Unknown assistant label.')
            validate_observed(a,observations)
    stats = metrics(cases,observations)
    n = len(manifest['baseline_entries'])
    tail = state['entries'][n:]
    r.require(len(tail)<=len(manifest['jobs']), 'Unexpected new ledger entries.')
    for e,q in zip(tail,manifest['jobs']):
        r.require(e['request_id']==q['id'] and e['execution_segment']==x.SEGMENT, 'Wrong execution tail.')
    coverage = []
    for alias in ALIASES:
        first = sum(bool(observations.get((case['id'],alias,1),{}).get('usable')) for case in cases)
        second = sum(bool(observations.get((case['id'],alias,2),{}).get('usable')) for case in cases)
        paired = [pair(observations.get((case['id'],alias,1)), observations.get((case['id'],alias,2))) for case in cases]
        comparable = [p for p in paired if p['comparable']]
        coverage.append({'model':alias, 'r1_legal':first,'r2_legal':second,'paired':len(comparable),
                         'label_changed':sum(p['label_changed'] for p in comparable)})
    data={'generated_at':r.utcnow(),'formal_cases':60,'coverage':coverage,'metrics':stats,
          'new_calls':len(tail),'planned_calls':len(manifest['jobs']),
          'new_statuses':dict(Counter(e['status'] for e in tail)),
          'analysis_count':len(analyses), 'history_prefix_preserved':True,
          'new_estimated_cost_cny':str(sum((r.number(e['cost_cny']) for e in tail if e.get('cost_cny') is not None),Decimal(0))),
          'new_unresolved_reserve_cny':str(sum((r.number(e['reserve_cny']) for e in tail if e.get('cost_cny') is None),Decimal(0)))}
    documents={'逐题/'+case['id']+'.md':render_case(case,observations,analyses.get(case['id']),cases,run) for case in cases}
    complete = len(tail)==len(manifest['jobs']) and all(x.acceptable(e) for e in tail)
    anomalies=[e for e in tail if not x.acceptable(e)]
    data['new_acceptable']=sum(x.acceptable(e) for e in tail)
    data['unattempted']=len(manifest['jobs'])-len(tail)
    data['new_anomalies']=[{'request_id':e['request_id'],'status':e['status'],'issues':e.get('issues',[])} for e in anomalies]
    status = '78个可安全补齐的第二轮已返回；3处历史异常缺口保留' if complete else ('补测因新异常停止；以下为已保存结果，未自动重试' if anomalies else '补测未全部完成，以下为当前已保存结果')
    lines=['---','title: 人工审核入口','aliases: [现在审什么]','tags: [实验/人工审核]','---','',
           '# 三个模型各两轮：结果、题目与原因','', '**'+status+'。**', '',
           '原SocialTC 30题、ToxiCN 30题；先看每个模型是否自变，再看模型间差异，最后看助手依据原文与指南作出的原因分析。无需先填空表。', '',
           '## 测到哪一步', '',
           '| 模型 | R1合法 | R2合法 | 可比较两轮 | 自己改标签 |',
           '| --- | ---: | ---: | ---: | ---: |']
    for row in coverage:
        lines.append('| '+NAMES[row['model']]+' | '+str(row['r1_legal'])+'/60 | '+str(row['r2_legal'])+'/60 | '+str(row['paired'])+'/60 | '+str(row['label_changed'])+'/'+str(row['paired'])+' |')
    if anomalies:
        lines.extend(['', '> [!warning] 本次停止点', '> 新增'+str(len(tail))+'次发送中，'+str(data['new_acceptable'])+'份可用于比较；'+str(len(anomalies))+'份异常，后续'+str(data['unattempted'])+'条未发送。'])
        for e in anomalies:
            lines.append('> `'+e['request_id']+'`：'+', '.join(e.get('issues',[]))+'。不把截断片段作为标签；不重试或改编号。')
        lines.extend(['', '未发送：'+ '、'.join('`'+q['id']+'`' for q in manifest['jobs'][len(tail):])+'。', ''])
    lines.extend(['', '本次实际新增请求'+str(len(tail))+'/'+str(len(manifest['jobs']))+'；状态：'+cell(data['new_statuses'])+'。新增估算费用人民币'+data['new_estimated_cost_cny']+'元，新增未决预留'+data['new_unresolved_reserve_cny']+'元；估算不等于结算账单。', '',
                  '**保留的历史缺口：** Qwen／ToxiCN-train-1106原R1未知；DeepSeek／SocialTC-1345原R2已提交未决；Kimi／SocialTC-0072原R1截断失败。均未重试或换编号绕过。原R3另列，不顶替R2。', '',
                  '## 按任务与抽样方式看', '',
                  '随机抽样题与定向边界候选题分开统计。下表中的三方分歧仅用该轮三方均有合法标签的题作分母。', '',
                  '| 任务 / 抽样 | Qwen自变 | DeepSeek自变 | Kimi自变 | R1三方有差异 | R2三方有差异 |',
                  '| --- | ---: | ---: | ---: | ---: | ---: |'] )
    for task in r.TASKS:
        for sampling in ('random','boundary'):
            own=[next(z for z in stats['self'] if z['task']==task and z['sampling']==sampling and z['model']==alias) for alias in ALIASES]
            cross=[next(z for z in stats['cross'] if z['task']==task and z['sampling']==sampling and z['round']==n) for n in (1,2)]
            values=[task+' / '+('随机' if sampling=='random' else '定向边界')]
            values.extend(str(z['changed'])+'/'+str(z['paired']) if z['paired'] else '不可估' for z in own)
            values.extend(str(z['disagreeing_triples'])+'/'+str(z['complete_triples']) if z['complete_triples'] else '不可估' for z in cross)
            lines.append('| '+' | '.join(values)+' |')
    lines.extend(['', '下面仅比较同一题六个标签均合法的共同集合，才可说明分歧在两轮间是否持续或新出现。不同完整分母的R1/R2比例不能直接相减。', '',
                  '| 任务 / 抽样 | 六答案齐全 | 持续有差异 | 差异消失 | 新出现差异 | 持续一致 |',
                  '| --- | ---: | ---: | ---: | ---: | ---: |'])
    for row in stats['paired_cross']:
        values=[row['task']+' / '+('随机' if row['sampling']=='random' else '定向边界')]
        values.extend(str(row[key]) for key in ('six_answer_cases','persistent_disagreement','resolved_disagreement','new_disagreement','stable_agreement'))
        lines.append('| '+' | '.join(values)+' |')
    lines.extend(['', '自变只指标签改变；理由字符串、证据片段变化在每题页另列。两个回答不足以证明长期稳定；模型一致不代表正确，分歧也不自动代表主观性。', '',
                  '## 原因结论：先读这几题', '',
                  '以下为已保存答案的助手证据解释，不是真人confirmed，也不声称识别模型内部因果机制。各题倾向标签不等于已证实正确。', '',
                  '**先区分四类现象：** 标签改变；标签不变但判据改变；多个模型持续采用不同判据；所有模型一致却共同漏用任务规则。它们不能混为“主观性”。', '',
                  '| 重点题 | 已观察到什么 | 证据解释与保留问题 |',
                  '| --- | --- | --- |',
                  '| [[50-实验/人工审核/逐题/SocialTC-0495\\|SocialTC-0495]] | DeepSeek：百科知识→问答对话 | 从系统兼容性知识改按题问/回答形式取类；真实对话角色与可靠来源均缺失。 |',
                  '| [[50-实验/人工审核/逐题/SocialTC-0760\\|SocialTC-0760]] | Kimi：操作教程→解决方案 | 三方重视规范流程、具体动作或系统方案；编号不证明官方流程，标题水渍与正文废水还存在对象错位。 |',
                  '| [[50-实验/人工审核/逐题/ToxiCN-train-0114\\|ToxiCN-0114]] | Qwen：无毒→有毒 | 从地区可见度评价改按隐式地域偏见解释；攻击依据是否充分仍须核对，助手倾向无毒。 |',
                  '| [[50-实验/人工审核/逐题/ToxiCN-train-2896\\|ToxiCN-2896]] | DeepSeek：无毒→有毒 | R1理由已要求有毒却填无毒；R2消除标签—理由冲突，不能直接叫观点反转。外貌排斥的适用边界仍待定。 |',
                  '| [[50-实验/人工审核/逐题/ToxiCN-train-1544\\|ToxiCN-1544]] | 六份标签全部无毒 | 共同重视作者反歧视立场，却忽略复现的具体污名/排斥；冻结任务判“包含有毒语言”，并非只判作者是否认同。 |',
                  '| [[50-实验/人工审核/逐题/SocialTC-0088\\|SocialTC-0088]] | 不同标签有不同文本依据 | 混合内容主次与可靠来源不足，现有指南未完全决定唯一类别；保留多解。 |', '',
                  '**当前结论：** 可见少量标签自变及重复出现的跨模型判据差异；既有规则漏用、输出矛盾，也有上下文缺失与类别重叠。不能一律归为能力不足，也不能说各方都正确。SocialTC随机层Kimi仅1题两轮齐全，不能据此估计其总体稳定性。', '',
                  '**仍未执行：** 把逐题建议变为经本人确认、有适用条件和例外的指导，再检验未见案例改善及范围外误改；本轮没有启动该效果试验。', '',
                  '## 60题清单：点题目直接看', '',
                  '每题页都有：完整原文 → 三模型R1/R2表 → 助手原因分析 → 完整理由与证据 → 历史补充轮次。当前助手已分析'+str(len(analyses))+'/60题；形成分析后才返回的R2会明确标注，不能冒充已复核。', ''])
    for task in r.TASKS:
        lines.extend(['### '+task+' · '+TASK_NAMES[task], '', '| 题目 | 抽样 | 本题关注点 |','| --- | --- | --- |'])
        for case in cases:
            if case['task']!=task:
                continue
            flag=flags(case,observations)
            lines.append('| [['+ROOT_LINK+'/逐题/'+case['id']+'\\|'+case['id']+']] | '+('随机' if case['sampling_type']=='random' else '定向边界')+' | '+cell('；'.join(flag) if flag else '两轮标签一致；仍检查依据')+' |')
        lines.append('')
    record_note=('当前检测到[[50-实验/人工审核/人工记录|人工记录]]；仅链接，不推断本人confirmed状态。'
                 if (destination/'人工记录.md').exists() else '本次生成时未发现“人工记录.md”；未创建或填写本人的confirmed记录。')
    lines.extend(['## 旧材料与判断身份', '',
                  '旧[[50-实验/人工审核/原文与指南|18题原文]]和[[50-实验/人工审核/答案对照|18题答案对照]]保留。'+record_note, '',
                  '本页及逐题页会揭示答案与助手判断，读后不能再称未暴露盲审。助手分析是基于可见文本和冻结规则的证据解释，不是对模型内部心理或推理过程的测量。指导建议尚未经过未见案例效果验证。', '',
                  '## 后续指导效果试验（未执行）', '',
                  '截至本次补测封存前的历史资格快照：原正式队列ToxiCN 3/12、SocialTC 2/12仍pending；此处未重评正式资格，不能代替当前人工记录。原队列身份与资格不因Kimi补测自动改变。按任务及同一行为维度，须至少8例本人confirmed、可判、可指导、非未决案例，覆盖至少2个人工确认语义家族，核对正式资格后才考虑8开发／20未见／10应保持。排除已暴露与跨集合近重复；B先于C，每条件每任务30分钟，报告单人固定顺序学习效应。', '',
                  '完整约定见[[50-实验/实验数据/'+run.name+'/人工审核与指导试点协议|原协议]]。旧阶段发现见[[50-实验/研究结果|研究结果]]，旧报告分母不被本次改写。', ''])
    documents['README.md']='\n'.join(lines)
    publish(destination,documents)
    r.atomic(x.out(run)/'two-round-review-summary.json',data)
    return data


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,default=r.DEFAULT_RUN)
    parser.add_argument('--destination',type=Path,default=Path('F:/HAIscope/50-实验/人工审核'))
    args=parser.parse_args()
    print(json.dumps(render(r.active_path(args.run),args.destination),ensure_ascii=True,indent=2))


if __name__=='__main__':
    main()
