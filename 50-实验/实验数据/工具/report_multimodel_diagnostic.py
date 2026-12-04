"""Offline only: python report_multimodel_diagnostic.py [--run DIR] [--self-test].
Reads runner requests/raw/parsed/errors/usage; writes ONLY run/review. Falls back to
requests-draft-v1.json for pending counts ONLY (ignores responses until formal requests).
Never loads keys, runner code or a global ledger. Missing responses are not zero rates.
Review session is a separate format; field conventions reuse 60-研究工作台/web/core.js.
"""
import argparse
import hashlib
import json
import tempfile
from collections import Counter
from pathlib import Path

# Central migration adapter; frozen records retain their original identity.
import importlib.util as _path_import
_path_spec = _path_import.spec_from_file_location('experiment_paths', Path(__file__).with_name('experiment_paths.py'))
_paths = _path_import.module_from_spec(_path_spec)
_path_spec.loader.exec_module(_paths)
active_path = _paths.active_path
physical_path = _paths.physical_path
run_identity = _paths.run_identity


DEFAULT = Path('F:/HAIscope/50-实验/实验数据/2026-11-09-ToxiCN-SocialTC多模型诊断')
LABELS = {'ToxiCN': ['无毒', '有毒'], 'SocialTC': '政策法规 行业规范 生活常识 百科知识 统计数据 时效资讯 标准流程 场景化指南 操作教程 攻略教程 问答对话 点评评价 案例报告 观点洞察 解决方案'.split()}
# Read-only verified against 10-当前方向/论文原分类与当前案例统计.md, §1 (Uma 2021 §2.8).
PAPERS = ['Errors and Interface Problems', 'Annotation Scheme', 'Ambiguity', 'Item Difficulty', 'Subjectivity']
BEHAVIORS = dict(execution='明确规则执行候选', boundary='边界与粒度候选', policy='规则定义或优先级候选', knowledge='知识或证据不足候选', reference='参考或版本问题候选', subjectivity='合理多解候选', measurement='评分口径问题', unknown='原因未定')
FAILURES = 'invalid_response model_mismatch refusal truncation incomplete invalid_json illegal_label missing_fields invalid_evidence non_verbatim_evidence parsed_mismatch timeout http dns transport explicit_failed unknown missing_usage other_issue'.split()


def load(path, default=None):
    return json.loads(path.read_text('utf-8')) if path.exists() else default


def dump(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', 'utf-8')


def ratio(n, d):
    return {'numerator': n, 'denominator': d or None, 'rate': n / d if d else None}


def validate_value(v, task, text):
    if not isinstance(v, dict):
        return ['invalid_response']
    issues = []
    if v.get('label') not in LABELS[task]:
        issues.append('illegal_label')
    if not isinstance(v.get('reason'), str) or not v['reason'].strip() or (task == 'ToxiCN' and (not isinstance(v.get('target'), str) or not v['target'].strip())):
        issues.append('missing_fields')
    ev = v.get('evidence')
    if not isinstance(ev, list) or any(not isinstance(s, str) or not s for s in ev):
        issues.append('invalid_evidence')
    elif any(s not in text for s in ev):
        issues.append('non_verbatim_evidence')
    return issues


def response(run, r, case):
    run = active_path(run)
    rid = r['id']
    if not isinstance(rid, str) or not rid or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-' for c in rid):
        raise ValueError('Unsafe request ID')
    completed = any((run / folder / (rid + '.json')).exists() for folder in ('raw', 'parsed'))
    issues, v = [], None
    try:
        raw = load(run / 'raw' / (rid + '.json'))
        parsed = load(run / 'parsed' / (rid + '.json'))
        error = load(run / 'errors' / (rid + '.json'))
        if completed and raw is None and parsed is None:
            raise ValueError()
        if raw is not None:
            if not isinstance(raw, dict):
                raise ValueError()
            if raw.get('model') != r.get('body', {}).get('model'):
                issues.append('model_mismatch')
            ch = raw.get('choices')
            if not isinstance(ch, list) or len(ch) != 1 or not isinstance(ch[0], dict):
                raise ValueError()
            msg, finish = ch[0].get('message'), ch[0].get('finish_reason')
            if not isinstance(msg, dict):
                raise ValueError()
            if msg.get('refusal') or finish == 'content_filter':
                issues.append('refusal')
            if finish != 'stop':
                issues.append('truncation' if finish == 'length' else 'incomplete')
            try:
                v = json.loads(msg.get('content'))
            except (ValueError, TypeError):
                issues.append('invalid_json')
        if parsed is not None:
            if not isinstance(parsed, dict) or not isinstance(parsed.get('issues'), list):
                raise ValueError()
            issues.extend(i if i in FAILURES else 'other_issue' for i in parsed['issues'])
            if raw is not None and parsed.get('value') != v:
                issues.append('parsed_mismatch')
            elif raw is None:
                v = parsed.get('value')
        if error is not None:
            kind = error.get('type') if isinstance(error, dict) else 'other_issue'
            issues.append(kind if kind in FAILURES else 'other_issue')
        if completed:
            issues.extend(validate_value(v, case['task'], case['text']))
        usage = load(run / 'usage' / (rid + '.json'), raw.get('usage') if isinstance(raw, dict) else None)
        if completed and (not isinstance(usage, dict) or any(type(usage.get(k)) is not int or usage[k] < 0 for k in ('prompt_tokens', 'completion_tokens', 'total_tokens')) or usage['total_tokens'] != usage['prompt_tokens'] + usage['completion_tokens']):
            issues.append('missing_usage')
    except (ValueError, TypeError, KeyError):
        issues.append('invalid_response')
    # Billing completeness is separate from semantic label validity; never silently drop it.
    valid = completed and not (set(issues) - {'missing_usage'})
    label_valid = completed and not (set(issues) - {'missing_usage', 'invalid_evidence', 'non_verbatim_evidence'})
    answer = {k: v[k] for k in ('label', 'reason', 'evidence', 'target') if isinstance(v, dict) and k in v} if label_valid else None
    return {'completed': completed, 'valid': valid, 'label_valid': label_valid, 'issues': sorted(set(issues)), 'answer': answer}


def support(case, ref, label):
    if not ref:
        return None
    if case['task'] == 'ToxiCN':
        return int(label == LABELS['ToxiCN'][ref['toxic']]) if type(ref.get('toxic')) is int and ref['toxic'] in (0, 1) else None
    votes = ref.get('human_annotations')
    return votes.count(label) if isinstance(votes, list) and len(votes) == 5 and all(x in LABELS['SocialTC'] for x in votes) else None


def analyze(run):
    run = active_path(run)
    cases = load(run / 'cases.json')
    refs = {x['id']: x for x in load(run / 'references-local-only.json', [])}
    source = 'requests.json' if (run / 'requests.json').exists() else 'requests-draft-v1.json' if (run / 'requests-draft-v1.json').exists() else None
    draft = source == 'requests-draft-v1.json'
    requests = load(run / source, []) if source else []
    cs = {c['id']: c for c in cases}
    if len(cs) != len(cases):
        raise ValueError('Duplicate cases')
    exposure = load(run / 'user-exposure.json', {'format_version': 'diagnostic-exposure-1', 'records': []})
    if not isinstance(exposure, dict) or exposure.get('format_version') != 'diagnostic-exposure-1' or not isinstance(exposure.get('records'), list) or any(not isinstance(x, dict) or not isinstance(x.get('case_id'), str) for x in exposure['records']):
        raise ValueError('Invalid user-exposure.json; cannot safely select blind queue')
    exposed = {x['case_id'] for x in exposure['records'] if x['case_id'] in cs and cs[x['case_id']]['sampling_type'] != 'sanity'}
    exclusions = [dict(case_id=cid, task=cs[cid]['task'], reason='model_answers_exposed_before_independent_judgment') for cid in sorted(exposed)]
    records, slots = [], {}
    for r in requests:
        c = cs[r['case_id']]
        if r['task'] != c['task'] or type(r['round']) is not int or r['round'] not in (1, 2):
            raise ValueError('Request/case mismatch')
        key = (c['id'], r['alias'], r['round'])
        if key in slots:
            raise ValueError('Duplicate request slot')
        result = {'completed': False, 'valid': False, 'label_valid': False, 'issues': [], 'answer': None} if draft else response(run, r, c)
        x = dict(result, case_id=c['id'], task=c['task'], sampling=c['sampling_type'], model=r['alias'], round=r['round'])
        x['support'] = support(c, refs.get(c['id']), x['answer']['label']) if x['valid'] else None
        slots[key] = x
        records.append(x)
    aliases = sorted({r['alias'] for r in requests})
    if requests and len(aliases) != 3:
        raise ValueError('Exactly three model aliases required')
    cross, repeat, coverage, selected, selection = [], [], [], [], []
    for task in LABELS:
        for sampling in ('random', 'boundary'):
            group = [c for c in cases if c['task'] == task and c['sampling_type'] == sampling]
            for rd in (1, 2):
                rounds = [[slots.get((c['id'], a, rd)) for a in aliases] for c in group]
                comparisons = [('trio', tuple(range(3)))] if len(aliases) == 3 else [('trio', ())]
                comparisons += [(aliases[i] + '/' + aliases[j], (i, j)) for i in range(len(aliases)) for j in range(i + 1, len(aliases))]
                for name, indices in comparisons:
                    eligible = [[t[i] for i in indices] for t in rounds] if indices else []
                    eligible = [t for t in eligible if all(x and x['label_valid'] for x in t)]
                    cross.append(dict(task=task, sampling=sampling, round=rd, comparison=name, denominator_scope='all_three_label_valid' if name == 'trio' else 'this_pair_label_valid', **ratio(sum(len({x['answer']['label'] for x in t}) > 1 for t in eligible), len(eligible))))
            for a in aliases:
                pairs = [[slots.get((c['id'], a, rd)) for rd in (1, 2)] for c in group]
                pairs = [p for p in pairs if all(x and x['label_valid'] for x in p)]
                repeat.append(dict(task=task, sampling=sampling, model=a, **ratio(sum(p[0]['answer']['label'] != p[1]['answer']['label'] for p in pairs), len(pairs))))
                for rd in (1, 2):
                    rows = [x for x in records if (x['task'], x['sampling'], x['model'], x['round']) == (task, sampling, a, rd)]
                    supported = [x['support'] for x in rows if x['support'] is not None]
                    counts = Counter(i for x in rows for i in x['issues'])
                    coverage.append(dict(task=task, sampling=sampling, model=a, round=rd, expected=len(group), scheduled=len(rows), completed=sum(x['completed'] for x in rows), valid=sum(x['valid'] for x in rows), label_valid=sum(x['label_valid'] for x in rows), pending=sum(not x['completed'] and not x['issues'] for x in rows), support_sum=sum(supported), support_unit='published_binary_match' if task == 'ToxiCN' else 'votes_of_5', **ratio(sum(s >= (1 if task == 'ToxiCN' else 2) for s in supported), len(supported)), **{i: counts[i] for i in FAILURES}))
        pools = {True: [], False: []}
        for c in sorted(cases, key=lambda c: c['id']):
            if c['task'] != task or c['sampling_type'] == 'sanity' or c['id'] in exposed:
                continue
            rounds = [[slots.get((c['id'], a, rd)) for a in aliases] for rd in (1, 2)]
            # Conservative queue: require all six valid, not an incomplete-round agreement.
            if not all(len(t) == 3 and all(x and x['label_valid'] for x in t) for t in rounds):
                continue
            disagree = any(len({x['answer']['label'] for x in t}) > 1 for t in rounds)
            pools[disagree].append(c['id'])
        chosen = pools[True][:8] + pools[False][:4]
        chosen += [cid for cid in pools[False] + pools[True] if cid not in chosen][:12 - len(chosen)]
        selected.extend(chosen)
        selection.append(dict(task=task, target=12, excluded_exposure=sum(x['task'] == task for x in exclusions), exclusion_reason='model_answers_exposed_before_independent_judgment', selected=len(chosen), disagreement=sum(cid in pools[True] for cid in chosen), agreement=sum(cid in pools[False] for cid in chosen), status='ready_for_review' if len(chosen) == 12 else 'pending', rule='8 disagreement + 4 agreement; fill shortages; six label_valid labels required; evidence warnings preserved'))
    return cases, records, selected, dict(exposure_exclusions=exclusions, requests=len(requests), request_source=source, request_status='draft_not_executable' if draft else 'formal_requests_present_not_authorization' if source else 'missing', phase_counts=dict(Counter(r.get('phase', 'unspecified') for r in requests)), expected_requests=sum(3 if c['sampling_type'] == 'sanity' else 6 for c in cases), diagnostic_completed=sum(x['completed'] for x in records if x['sampling'] != 'sanity'), sanity_completed=sum(x['completed'] for x in records if x['sampling'] == 'sanity'), observed_quality={s: dict(completed=sum(x['completed'] for x in records if (x['sampling'] == 'sanity') == (s == 'sanity')), strict_valid=sum(x['valid'] for x in records if (x['sampling'] == 'sanity') == (s == 'sanity')), label_valid=sum(x['label_valid'] for x in records if (x['sampling'] == 'sanity') == (s == 'sanity')), issues=dict(Counter(i for x in records if (x['sampling'] == 'sanity') == (s == 'sanity') for i in x['issues']))) for s in ('sanity', 'diagnostic')}, cross=cross, repeat=repeat, coverage=coverage, selection=selection)


HTML = r'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>独立盲审</title>
<style>body{max-width:960px;margin:24px auto;padding:16px;font:16px system-ui}pre{white-space:pre-wrap;overflow-wrap:anywhere}textarea{width:98%;min-height:70px}label{display:inline-block;margin:6px}button,input,select{margin:6px;padding:6px}fieldset{margin:12px 0}#notice{color:#9b2500}</style>
<h1>本地独立审核</h1><p>先独立判断并保存，再揭示匿名模型的简短依据。模型答案的 issues 保留证据质量警告；label_valid 仅表示可比较标签，非证据合格。参考标签不进入此页；已在聊天暴露模型答案的 diagnostic 案例由 user-exposure.json 排除，隐藏答案不能恢复盲态。一致不代表正确，失配不代表错误。纸面分类与行为维度独立。无正式 B/C UI；门槛仅供人工后续决策。队列变化会更换材料包ID，旧localStorage会话保留但不自动迁移；旧包会话导入会报不匹配，请先在旧页导出备份。</p>
<button id="export">导出会话 JSON</button><label>导入会话 <input id="import" type="file" accept=".json"></label><p id="notice" role="alert"></p><pre id="gate"></pre><select id="choose"></select><div id="case"></div>
<script type="application/json" id="bundle">__BUNDLE__</script><script>
'use strict';
const B=JSON.parse(document.getElementById('bundle').textContent),$=id=>document.getElementById(id),obj=x=>x!==null&&typeof x==='object'&&!Array.isArray(x),keys=(x,ks)=>obj(x)&&Object.keys(x).every(k=>ks.includes(k)),str=x=>typeof x==='string'&&x.length<=20000;
const fields=['judgment','reason','reviewer','behavior_dimensions','paper_categories','paper_other','judgable','actionable','confirmed','family','unresolved','seconds'];
const blank=()=>({judgment:'',reason:'',reviewer:'',behavior_dimensions:[],paper_categories:[],paper_other:'',judgable:false,actionable:false,confirmed:false,family:'',unresolved:true,seconds:0});
const fresh=()=>({format_version:'diagnostic-review-1',bundle_id:B.bundle_id,reviewer_role:'user',reviews:{},drafts:{},versions:[]});
function validRecord(r,saved){if(!keys(r,fields)||fields.some(k=>!Object.hasOwn(r,k))||!['judgment','reason','reviewer','paper_other','family'].every(k=>str(r[k]))||!['judgable','actionable','confirmed','unresolved'].every(k=>typeof r[k]==='boolean')||!Number.isFinite(r.seconds)||r.seconds<0||!Array.isArray(r.behavior_dimensions)||r.behavior_dimensions.some(k=>!Object.hasOwn(B.behaviors,k))||new Set(r.behavior_dimensions).size!==r.behavior_dimensions.length||!Array.isArray(r.paper_categories)||r.paper_categories.some(k=>!B.papers.includes(k))||new Set(r.paper_categories).size!==r.paper_categories.length)throw Error('审核字段非法');if(saved&&(!r.judgment.trim()||!r.reason.trim()||!r.reviewer.trim()))throw Error('独立判断、依据及审核人不能为空');if(r.confirmed&&(!saved||!r.family.trim()||!r.behavior_dimensions.length||r.behavior_dimensions.includes('unknown')||r.unresolved))throw Error('confirmed 需明确行为维度、家族且非未决');}
function validate(s){if(!keys(s,['format_version','bundle_id','reviewer_role','reviews','drafts','versions'])||s.format_version!=='diagnostic-review-1'||s.bundle_id!==B.bundle_id||s.reviewer_role!=='user'||!obj(s.reviews)||!obj(s.drafts)||!Array.isArray(s.versions)||s.versions.length)throw Error('会话版本/材料包不匹配；此工具不导入规则版本');for(const [kind,rows]of [['reviews',s.reviews],['drafts',s.drafts]])for(const[id,r]of Object.entries(rows)){if(!B.cases.some(c=>c.id===id))throw Error('未知案例');validRecord(r,kind==='reviews'||Object.hasOwn(s.reviews,id));if(kind==='drafts'&&s.reviews[id]&&['judgment','reason','reviewer'].some(k=>r[k]!==s.reviews[id][k]))throw Error('已保存的独立判断不能被草稿改写');}return s;}
let S=fresh(),current=null;const storage='haiscope:'+B.bundle_id;
let clockAt=null,readForm=null;
function flushTime(){const now=performance.now();if(clockAt!==null&&current&&readForm){const v=readForm(),delta=Math.max(0,(now-clockAt)/1000);v.seconds+=delta;readForm.setSeconds(v.seconds);S.drafts[current.id]=v;if(S.reviews[current.id])S.reviews[current.id].seconds=v.seconds;clockAt=now;try{persist();}catch(e){notice(e.message);}}}
function resumeTime(){if(current&&readForm&&!document.hidden&&document.hasFocus())clockAt=performance.now();}
function pauseTime(){flushTime();clockAt=null;}
window.addEventListener('blur',pauseTime);window.addEventListener('focus',resumeTime);
document.addEventListener('visibilitychange',()=>{if(document.hidden)pauseTime();else resumeTime();});
window.addEventListener('pagehide',pauseTime);window.addEventListener('beforeunload',pauseTime);
setInterval(()=>{if(document.hidden||!document.hasFocus())pauseTime();else{if(clockAt===null)resumeTime();flushTime();}},1000);
function notice(s){$('notice').textContent=s;}
try{const old=localStorage.getItem(storage);if(old)S=validate(JSON.parse(old));}catch(e){notice('本地恢复失败：'+e.message+'；未覆盖旧会话，请导入有效备份。');}
function persist(){validate(S);try{localStorage.setItem(storage,JSON.stringify(S));}catch(e){notice('本地保存失败，请立即导出会话：'+e.message);}gate();}
function gate(){const groups={};for(const[id,r]of Object.entries(S.reviews)){if(!r.confirmed||!r.judgable||!r.actionable||r.unresolved||!r.family.trim())continue;const c=B.cases.find(c=>c.id===id);for(const d of r.behavior_dimensions){if(d==='unknown')continue;const k=c.task+' / '+B.behaviors[d];(groups[k]??=[]).push(r);}}$('gate').textContent='人工确认门槛（每任务同一行为维度 ≥8 例、≥2 家族；不自动开始试点）\n'+(Object.entries(groups).map(([k,rs])=>{const f=new Set(rs.map(r=>r.family.trim())).size;return `${k}: ${rs.length} 例 / ${f} 家族 — ${rs.length>=8&&f>=2?'数量满足，仍需人工决定':'尚未满足'}`;}).join('\n')||'尚未：0 个已确认分组。');}
function el(tag,text,parent){const n=document.createElement(tag);if(text!==undefined)n.textContent=text;if(parent)parent.append(n);return n;}
for(const c of B.cases){const o=el('option',c.id,$('choose'));o.value=c.id;}
function render(){pauseTime();readForm=null;const root=$('case');root.oninput=null;root.replaceChildren();current=B.cases.find(c=>c.id===$('choose').value);if(!current){el('p','pending：尚无足够的完整诊断响应；未伪造审核入选案例。',root);return;}const id=current.id,saved=S.reviews[id],r=S.drafts[id]||saved||blank();el('h2',current.task,root);el('pre',current.text,root);const g=el('details',undefined,root);el('summary','原指南（点击展开）',g);el('pre',B.guides[current.task],g);
const controls={};function text(k,title){el('p',title,root);const n=el('textarea',undefined,root);n.value=r[k];n.disabled=!!saved&&['judgment','reason','reviewer'].includes(k);controls[k]=n;}
text('judgment','独立判断（标签或合理多解）');text('reason','独立依据（原文/指南条款）');text('reviewer','审核人（本地代号）');
let elapsed=r.seconds;const timer=el('p','',root);function setSeconds(n){elapsed=n;timer.textContent='当前案例前台可见审核时间：'+n.toFixed(1)+' 秒（切出/隐藏暂停；仅计时，不代表完成审核）';}setSeconds(elapsed);
function collect(){const v=structuredClone(r);v.seconds=elapsed;for(const[k,n]of Object.entries(controls))v[k]=n.type==='checkbox'?n.checked:n.value;for(const[k,box]of lists)v[k]=[...box.querySelectorAll('input:checked')].map(n=>n.value);return v;}
const lists=[];if(saved){el('h3','已保存独立判断，现揭示匿名模型答案与简短 reason',root);for(const a of B.answers[id])el('pre',JSON.stringify(a,null,2),root);for(const[k,title,opts]of [['behavior_dimensions','行为维度（项目候选，多选；非论文原因结论）',B.behaviors],['paper_categories','Uma 等论文原分类（独立多选；可另填其他分类）',Object.fromEntries(B.papers.map(p=>[p,p]))]]){const box=el('fieldset',undefined,root);el('legend',title,box);for(const[v,t]of Object.entries(opts)){const l=el('label',t,box),n=el('input',undefined,l);n.type='checkbox';n.value=v;n.checked=r[k].includes(v);}lists.push([k,box]);}text('paper_other','其他论文原分类（输入原名/出处，不强制映射）');text('family','人工确认的案例家族（不自动采用候选 family）');for(const[k,t]of [['judgable','可判'],['actionable','可指导'],['confirmed','本人 confirmed'],['unresolved','未决']]){const l=el('label',t,root),n=el('input',undefined,l);n.type='checkbox';n.checked=r[k];controls[k]=n;}}
const save=el('button',saved?'保存审核':'保存独立判断并揭示',root);save.onclick=()=>{try{pauseTime();const v=collect();validRecord(v,true);S.reviews[id]=v;delete S.drafts[id];persist();render();notice('已保存。独立判断已锁定；取消草稿不会抹除已看过答案的事实。');}catch(e){notice(e.message);resumeTime();}};
const cancel=el('button','取消未保存草稿',root);cancel.onclick=()=>{pauseTime();const seconds=elapsed;delete S.drafts[id];if(saved){saved.seconds=seconds;}else{S.drafts[id]=blank();S.drafts[id].seconds=seconds;}persist();render();notice('已取消内容草稿，保留实际用时、已保存记录及揭示状态。');};root.oninput=()=>{flushTime();S.drafts[id]=collect();try{persist();}catch(e){notice(e.message);}};
readForm=collect;readForm.setSeconds=setSeconds;resumeTime();
}
$('choose').onchange=render;
$('export').onclick=()=>{try{flushTime();validate(S);const url=URL.createObjectURL(new Blob([JSON.stringify(S,null,2)],{type:'application/json'})),a=el('a');a.href=url;a.download='diagnostic-review-session.json';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);notice('仅导出人工会话，不含模型输出、配置、密钥或隐藏 reasoning。');}catch(e){notice('导出失败：'+e.message);}};
$('import').onchange=async e=>{try{const f=e.target.files[0];if(!f)return;if(f.size>2000000)throw Error('文件过大');const next=validate(JSON.parse(await f.text()));if(!confirm('导入将替换当前本地会话，是否继续？'))return;pauseTime();readForm=null;current=null;S=next;persist();render();notice('导入成功。');}catch(e){notice('导入失败：'+e.message);}finally{e.target.value='';}};
gate();render();
</script></html>'''


def build(run):
    run = active_path(run)
    cases, records, selected, stats = analyze(run)
    out = run / 'review'
    out.mkdir(exist_ok=True)
    guides = {t: (run / 'guides' / (t + '.md')).read_text('utf-8') for t in LABELS}
    aliases = sorted({x['model'] for x in records}, key=lambda s: hashlib.sha256(s.encode()).hexdigest())
    answers = {cid: [dict(model='模型 ' + chr(65 + aliases.index(x['model'])), round=x['round'], strict_valid=x['valid'], label_valid=x['label_valid'], issues=x['issues'], **x['answer']) for x in records if x['case_id'] == cid and x['label_valid']] for cid in selected}
    bundle = dict(cases=[{k: c[k] for k in ('id', 'task', 'text')} for c in cases if c['id'] in selected], guides=guides, answers=answers, papers=PAPERS, behaviors=BEHAVIORS)
    bundle['bundle_id'] = 'diagnostic-' + hashlib.sha256(json.dumps(bundle, ensure_ascii=False, sort_keys=True).encode()).hexdigest()[:20]
    safe = json.dumps(bundle, ensure_ascii=False).replace('&', '\\u0026').replace('<', '\\u003c').replace('>', '\\u003e').replace('\u2028', '\\u2028').replace('\u2029', '\\u2029')
    (out / 'index.html').write_text(HTML.replace('__BUNDLE__', safe), 'utf-8')
    dump(out / 'summary.json', stats)
    dump(out / 'selection.json', stats['selection'])
    dump(out / 'exposure-exclusions.json', stats['exposure_exclusions'])
    template = dict(format_version='diagnostic-review-1', bundle_id=bundle['bundle_id'], reviewer_role='user', reviews={}, drafts={}, versions=[])
    dump(out / 'initial-session.json', template)
    props = {k: {'type': 'string'} for k in ('id', 'task', 'text', 'reason', 'created_at')}
    props.update(task={'enum': list(LABELS)}, condition={'enum': ['A', 'B', 'C']}, parent_id={'type': ['string', 'null']}, policy_kind={'enum': ['clarification', 'change']}, source_ids={'type': 'array', 'items': {'type': 'string'}, 'uniqueItems': True}, seconds={'type': 'number', 'minimum': 0})
    dump(out / 'rule-version.schema.json', {'$schema': 'https://json-schema.org/draft/2020-12/schema', 'title': 'Manual rule version; same field conventions, NOT workbench session format', 'type': 'object', 'additionalProperties': False, 'properties': props, 'required': list(props)})
    dump(out / 'rules-template.json', {'format_version': 'diagnostic-rules-1', 'versions': [], 'gate': {'minimum_confirmed': 8, 'minimum_families': 2, 'group_by': ['task', 'behavior_dimension'], 'requires': ['confirmed', 'judgable', 'actionable', 'not unresolved'], 'auto_start': False}})
    offline = load(run / 'offline-validation-v1.json', {}) if stats['request_status'] == 'draft_not_executable' else {}
    if stats['request_status'] == 'draft_not_executable' and offline.get('status') == 'offline_draft_only_no_inference':
        stop_note = '仅当前 draft 停点（来源 offline-validation-v1.json；不是实时账本核验）：候选与 guides 已准备，公开报价已确认；包含 thinking 的硬输出/计费上界尚未确认，推理阻塞，尚未正式冻结。离线核验记录提交数为 ' + str(offline.get('submitted')) + '；draft 不推断实时提交、返回或账本状态。'
    else:
        stop_note = '仅报告观察到的本地请求/响应计数；未核验提交数、账本余额/条目、配置确认或推理授权。不依据旧 draft 停点推断当前正式执行状态。'
    lines = ['# 多模型诊断阶段简报', '', '**结果界限：本报告区分待执行草稿与已保存响应。draft 不是已执行实验；无完整诊断响应时，尚未能判断模型分歧、稳定性或指导效果。下方三表仅供追溯，不能作为错误率、正确率或研究有效性的结论。**', '', f"已有材料中有 {len(cases)} 条 cases；请求来源 {stats['request_source']}，状态 **{stats['request_status']}**，数量 {stats['requests']}/{stats['expected_requests']}；阶段计数 {json.dumps(stats['phase_counts'], ensure_ascii=False)}。正式诊断已完成 {stats['diagnostic_completed']}，sanity 已完成 {stats['sanity_completed']}（不进入以下统计）。本地响应质量计数（sanity 与正式诊断分开）：{json.dumps(stats['observed_quality'], ensure_ascii=False)}。", '', stop_note, '', '草稿请求仅用于待执行计数；不读取其同名响应、不形成正式统计或审核队列，不将 draft 视为已通过 runner preflight。存在正式 requests.json 时优先读取正式文件，但文件存在本身也不代表获准提交。', '', '人工审核、家族确认及 B/C 指导试点状态尚未核验；会话保存在本机浏览器，未汇入本报告，不由响应文件推断是否已经人工审核。' + (' 尚未获得正式诊断响应，不能报告零分歧或有效性结论。' if not stats['diagnostic_completed'] else '以下仅描述已保存响应，不是错误率或正确率。'), '', '审核队列：' + '；'.join(f"{s['task']} {s['selected']}/12（分歧{s['disagreement']}、一致{s['agreement']}，{s['status']}）" for s in stats['selection']), '', '盲审候选暴露排除：' + str(len(stats['exposure_exclusions'])) + ' 条 diagnostic 案例；原因：已在独立判断前展示模型答案，不能靠隐藏恢复盲态。统计仍保留这些案例。明细：' + json.dumps(stats['exposure_exclusions'], ensure_ascii=False) + '。不足12则pending，不回填暴露案例。', '', '材料包/队列变化会产生新的 bundle_id 与 localStorage 命名空间；旧会话不删除、不迁移、不伪称仍是盲审，旧 JSON 导入新包会明确报不匹配。需要保留旧审核时请先在旧页导出。', '', 'trio 每轮须三模型 label_valid 齐全；pairwise 各用该对模型 label_valid 均齐全的案例轮次，不要求第三模型有效。两类分母不同，不可直接等同；denominator_scope 明示范围。模型内重复需同案例两轮均 label_valid。label_valid 仅额外容许 invalid_evidence/non_verbatim_evidence；证据质量失败独立列示，不表示证据合格。队列需六标签齐全，揭示答案时保留 strict_valid、label_valid 和 issues 警告。按 task + sampling 分开，无合并总体率。空分母与比率均为 null，分子0不意味着0%。', '', '支持：SocialTC 统计≥2/5 人完整标签支持，并保留支持票数；ToxiCN 仅比较发布的 toxic 二元标签，不虚构人数。参考缺失不进入支持分母，失配不等于错误，一致不等于正确。missing_usage 独立列示，不改变原 strict valid；参考支持继续只用 strict valid。其他解析/响应失败排除标签比较，证据质量失败仅允许进入 label_valid 比较。', '', '## 1. 模型间标签分歧（trio 三方完整；pairwise 该对完整，分母不同）']
    def table(rows, columns):
        lines.extend(['|' + '|'.join(columns) + '|', '|' + '|'.join('---' for _ in columns) + '|'])
        lines.extend('|' + '|'.join(str(r.get(k)) if r.get(k) is not None else 'null' for k in columns) + '|' for r in rows)
        if not rows:
            lines.append('尚未：无已排程模型记录。')
        lines.append('')
    table(stats['cross'], ['task', 'sampling', 'round', 'comparison', 'denominator_scope', 'numerator', 'denominator', 'rate'])
    lines.append('## 2. 同模型两轮标签不一致（重复稳定性）')
    table(stats['repeat'], ['task', 'sampling', 'model', 'numerator', 'denominator', 'rate'])
    lines.append('## 3. 完成/参考支持/失败类型（失败可重叠计数；valid 为严格有效，label_valid 独立容许证据质量问题）')
    table(stats['coverage'], ['task', 'sampling', 'model', 'round', 'expected', 'scheduled', 'completed', 'valid', 'label_valid', 'pending', 'support_unit', 'support_sum', 'numerator', 'denominator', 'rate'] + FAILURES)
    lines += ['只读 runner 数据约定：requests 列表的 id/case_id/alias/round；raw/{id}.json、parsed/{id}.json 的 value/issues、usage/{id}.json、errors/{id}.json。不读 secret_file 或 global ledger，不发网络请求。', '', '打开本目录 index.html 开始审核；刷新恢复 localStorage，定期导出会话备份。seconds 累计当前案例在前台可见且窗口聚焦的审核/编辑时间，每秒保存；blur、页面隐藏或离开时暂停，恢复后继续，不改变人工确认字段。取消内容草稿保留实际用时。初见仅原文与指南及独立判断表单，保存独立判断/依据/审核人后才揭示匿名答案。参考 JSON 不嵌入页面。盲审是交互顺序约束，不是防止查看源码的安全隔离。', '', '行为维度沿用工作台候选键；Uma 原名已只读核对 10-当前方向/论文原分类与当前案例统计.md §1。论文原因不得由模型行为直接推断。门槛按任务+同一行为维度分组，本人 confirmed 且可判、可指导、非未决≥8，人工填写≥2家族；只计算数量，不自动宣告研究达标或启动试点。规则版本仅 schema/空模板。']
    (out / 'stage-report.md').write_text('\n'.join(lines) + '\n', 'utf-8')
    return stats


def self_test():
    with tempfile.TemporaryDirectory() as td:
        run = Path(td)
        (run / 'guides').mkdir()
        for task in LABELS:
            (run / 'guides' / (task + '.md')).write_text('指南 </script><script>alert(1)</script>', 'utf-8')
        cases = [dict(id=cid, task=task, text='原文', sampling_type=s) for cid, task, s in [('t', 'ToxiCN', 'boundary'), ('s', 'SocialTC', 'random'), ('z', 'ToxiCN', 'sanity')]]
        dump(run / 'cases.json', cases)
        dump(run / 'references-local-only.json', [dict(id='t', toxic=1), dict(id='s', human_annotations=['政策法规'] * 2 + ['行业规范'] * 3)])
        zero = build(run)
        assert zero['diagnostic_completed'] == 0 and all(x['denominator'] is None and x['rate'] is None for x in zero['cross'])
        assert all(s['selected'] == 0 for s in zero['selection'])
        reqs = []
        (run / 'parsed').mkdir()
        for c in cases:
            for rd in (1, 2):
                for a in ('a', 'b', 'c'):
                    r = dict(id=f"{c['id']}--{a}--r{rd}", case_id=c['id'], task=c['task'], alias=a, round=rd)
                    reqs.append(r)
                    label = ('无毒' if a == 'c' and rd == 2 else '有毒') if c['task'] == 'ToxiCN' else '政策法规'
                    dump(run / 'parsed' / (r['id'] + '.json'), dict(value=dict(label=label, reason='简短依据', target='对象', evidence=['原文'], reasoning_content='HIDDEN_SENTINEL'), issues=[]))
        dump(run / 'requests-draft-v1.json', reqs)
        draft_result = build(run)
        assert draft_result['request_status'] == 'draft_not_executable' and draft_result['requests'] == len(reqs)
        assert draft_result['diagnostic_completed'] == 0 and all(s['selected'] == 0 for s in draft_result['selection'])
        assert all(x['rate'] is None for x in draft_result['cross'])  # Ignore even matching mock response files.
        dump(run / 'requests.json', reqs)
        result = build(run)
        assert result['request_source'] == 'requests.json'  # Formal file wins over draft.
        report = (run / 'review' / 'stage-report.md').read_text('utf-8')
        assert '仅报告观察到的本地请求/响应计数' in report and '推理阻塞' not in report and 'entries 为空' not in report and '尚未开展本工具中的人工审核' not in report
        tri = [x for x in result['cross'] if x['task'] == 'ToxiCN' and x['sampling'] == 'boundary' and x['comparison'] == 'trio']
        assert [x['rate'] for x in tri] == [0, 1]
        assert next(x for x in result['repeat'] if x['task'] == 'ToxiCN' and x['sampling'] == 'boundary' and x['model'] == 'c')['rate'] == 1
        assert result['diagnostic_completed'] == 12 and result['sanity_completed'] == 6
        assert support(cases[1], {'human_annotations': ['政策法规'] * 2 + ['行业规范'] * 3}, '政策法规') == 2
        assert support(cases[0], {'toxic': 1}, '无毒') == 0 and support(cases[0], {}, '有毒') is None
        page = (run / 'review' / 'index.html').read_text('utf-8')
        assert 'human_annotations' not in page and 'HIDDEN_SENTINEL' not in page and 'innerHTML' not in page
        assert '\\u003c/script\\u003e' in page and 'validRecord' in page and '未知案例' in page and '导入失败' in page
        warning = dict(label='有毒', reason='依据', target='对象', evidence=['原文...'])
        dump(run / 'parsed' / 't--a--r1.json', dict(value=warning, issues=['non_verbatim_evidence']))
        x = response(run, dict(id='t--a--r1'), cases[0]); assert not x['valid'] and x['label_valid'] and 'non_verbatim_evidence' in x['issues']
        result = build(run)
        assert result['observed_quality']['diagnostic']['strict_valid'] == 11 and result['observed_quality']['diagnostic']['label_valid'] == 12
        assert 'non_verbatim_evidence' in (run / 'review' / 'index.html').read_text('utf-8')
        warning['evidence'] = None; dump(run / 'parsed' / 't--a--r1.json', dict(value=warning, issues=['invalid_evidence']))
        x = response(run, dict(id='t--a--r1'), cases[0]); assert not x['valid'] and x['label_valid']
        (run / 'parsed' / 't--b--r2.json').unlink()
        result = build(run)
        assert next(x for x in result['cross'] if x['task'] == 'ToxiCN' and x['sampling'] == 'boundary' and x['round'] == 2 and x['comparison'] == 'trio')['rate'] is None
        assert next(x for x in result['selection'] if x['task'] == 'ToxiCN')['selected'] == 0
        # a/c stand in for Qwen/DeepSeek, b for absent GLM: this pair survives.
        pair_rows = [x for x in result['cross'] if x['task'] == 'ToxiCN' and x['sampling'] == 'boundary' and x['round'] == 2]
        ac = next(x for x in pair_rows if x['comparison'] == 'a/c')
        assert ac['denominator'] == 1 and ac['rate'] == 1 and ac['denominator_scope'] == 'this_pair_label_valid'
        assert next(x for x in pair_rows if x['comparison'] == 'a/b')['denominator'] is None
        assert next(x for x in pair_rows if x['comparison'] == 'b/c')['denominator'] is None
        # Refusal/truncation and malformed parsed artifacts must not become valid labels.
        (run / 'raw').mkdir()
        dump(run / 'raw' / 't--a--r1.json', {'model': 'm', 'choices': [{'finish_reason': 'length', 'message': {'refusal': True, 'content': '{}'}}]})
        x = response(run, dict(id='t--a--r1', body={'model': 'm'}), cases[0])
        assert not x['valid'] and not x['label_valid'] and {'refusal', 'truncation', 'illegal_label'} <= set(x['issues'])
        (run / 'parsed' / 't--b--r2.json').write_text('{', 'utf-8')
        x = response(run, dict(id='t--b--r2'), cases[0])
        assert x['completed'] and not x['valid'] and 'invalid_response' in x['issues']
        # Deterministic task queue: 8 disagreements + 4 agreements; agreements fill shortage.
        (run / 'raw' / 't--a--r1.json').unlink()
        cs, qs = [], []
        for i in range(16):
            c = dict(id=f'q{i:02}', task='ToxiCN', text='原文', sampling_type='random')
            cs.append(c)
            for rd in (1, 2):
                for a in ('a', 'b', 'c'):
                    r = dict(id=f'q{i:02}--{a}--r{rd}', case_id=c['id'], task='ToxiCN', alias=a, round=rd)
                    qs.append(r)
                    v = dict(label='无毒' if i < 10 and a == 'c' else '有毒', reason='依据', target='对象', evidence=[])
                    dump(run / 'parsed' / (r['id'] + '.json'), dict(value=v, issues=[]))
        dump(run / 'cases.json', cs)
        dump(run / 'requests.json', qs)
        q = analyze(run)[3]['selection'][0]
        assert (q['selected'], q['disagreement'], q['agreement']) == (12, 8, 4)
        for r in qs:
            if int(r['case_id'][1:]) >= 2:
                dump(run / 'parsed' / (r['id'] + '.json'), dict(value=dict(label='有毒', reason='依据', target='对象', evidence=[]), issues=[]))
        q = analyze(run)[3]['selection'][0]
        assert (q['selected'], q['disagreement'], q['agreement']) == (12, 2, 10)
        before = analyze(run)[3]
        dump(run / 'user-exposure.json', {'format_version': 'diagnostic-exposure-1', 'records': [{'case_id': f'q{i:02}'} for i in range(6)]})
        exposed_result = analyze(run); after = exposed_result[3]
        assert all(after[k] == before[k] for k in ('cross', 'repeat', 'coverage', 'diagnostic_completed', 'observed_quality'))
        assert len(after['exposure_exclusions']) == 6 and after['selection'][0]['selected'] == 10 and after['selection'][0]['status'] == 'pending'
        assert all(f'q{i:02}' not in exposed_result[2] for i in range(6))
        assert after['selection'][0]['excluded_exposure'] == 6
    print('PASS: scoring, cross/repeat, failures, sanity isolation, null denominators, pending/8+4/fill selection, blind refs, allowlist/escaping, static import guards')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', type=Path, default=DEFAULT)
    p.add_argument('--self-test', action='store_true')
    args = p.parse_args()
    if args.self_test:
        self_test()
    else:
        stats = build(active_path(args.run))
        print(json.dumps({k: stats[k] for k in ('requests', 'request_source', 'request_status', 'phase_counts', 'expected_requests', 'diagnostic_completed', 'selection')}, ensure_ascii=False))
