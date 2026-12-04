"""Summarize actual returned diagnostic labels and disagreements; no model calls."""
import argparse
import importlib.util
import json
from collections import Counter
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path

# Central migration adapter; frozen records retain their original identity.
import importlib.util as _path_import
_path_spec = _path_import.spec_from_file_location('experiment_paths', Path(__file__).with_name('experiment_paths.py'))
_paths = _path_import.module_from_spec(_path_spec)
_path_spec.loader.exec_module(_paths)
active_path = _paths.active_path
physical_path = _paths.physical_path
run_identity = _paths.run_identity


RUN = Path('F:/HAIscope/50-实验/实验数据/2026-11-09-ToxiCN-SocialTC多模型诊断')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, default=RUN)
    args = parser.parse_args()
    run = active_path(args.run)
    spec = importlib.util.spec_from_file_location('report', Path(__file__).with_name('report_multimodel_diagnostic.py'))
    report = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(report)
    cases, records, selected, stats = report.analyze(run)
    config = _paths.runtime_config(run, report.load(run / 'configuration/frozen-models.json'))
    ledger = report.load(Path(config['global_ledger']))
    _paths.validate_ledger_identity(config['global_ledger'], ledger['entries'])
    entries = [e for e in ledger['entries'] if e['run'] == run_identity(run)]
    aliases = ['qwen', 'deepseek', 'glm']
    slots = {(r['case_id'], r['model'], r['round']): r for r in records}
    diagnostics = [c for c in cases if c['sampling_type'] != 'sanity']
    rows = []
    def answer(cid, alias, rd):
        r = slots.get((cid, alias, rd))
        if not r or not r['completed']:
            return '待返回'
        return r['answer']['label'] if r.get('label_valid', r['valid']) and r.get('answer') else '无有效标签'
    for case in diagnostics:
        labels = {a: [answer(case['id'], a, rd) for rd in (1, 2)] for a in aliases}
        differences = []
        available_disagreement = []
        for rd in (1, 2):
            valid = [slots.get((case['id'], a, rd)) for a in aliases]
            valid = [r for r in valid if r and r.get('label_valid', r['valid']) and r.get('answer')]
            if len(valid) >= 2 and len({r['answer']['label'] for r in valid}) > 1:
                available_disagreement.append(rd)
            if len(valid) == 3 and len({r['answer']['label'] for r in valid}) > 1:
                differences.append(rd)
        changes = [a for a in aliases if all(v not in ('待返回', '无有效标签') for v in labels[a]) and labels[a][0] != labels[a][1]]
        rows.append(dict(id=case['id'], task=case['task'], sampling=case['sampling_type'],
                         labels=labels, complete_trio_disagreement_rounds=differences,
                         available_pair_disagreement_rounds=available_disagreement, repeat_changed=changes))
    now = datetime.now(timezone.utc).isoformat()
    actual = sum((Decimal(e['cost_cny']) for e in entries if e.get('cost_cny') is not None), Decimal(0))
    pending_reserve = sum((Decimal(e['reserve_cny']) for e in entries if e.get('cost_cny') is None), Decimal(0))
    continuation = report.load(run / 'pair-continuation-v1.json', None)
    question_counts = []
    for task in ('ToxiCN', 'SocialTC'):
        group = [row for row in rows if row['task'] == task]
        active = [row for row in group if any(v != '待返回' for ls in row['labels'].values() for v in ls)]
        pair = [row for row in active if all(v not in ('待返回', '无有效标签') for a in ('qwen', 'deepseek') for v in row['labels'][a])]
        question_counts.append(dict(task=task, expected_distinct_questions=len(group),
            started_distinct_questions=len(active), qwen_deepseek_both_rounds_complete=len(pair),
            qwen_deepseek_disagreement_cases=sum(any(row['labels']['qwen'][k] != row['labels']['deepseek'][k] for k in (0, 1)) for row in pair),
            any_observed_model_disagreement_cases=sum(bool(row['available_pair_disagreement_rounds']) for row in active)))
    summary = dict(snapshot_at_utc=now, attempted=len(entries), statuses=dict(Counter(e['status'] for e in entries)),
                   pair_continuation_present=bool(continuation), question_counts=question_counts,
                   continuation_counts=dict(Counter(e['status'] for e in entries if e.get('execution_segment') == 'pair-continuation-v1')),
                   estimated_returned_cost_cny=str(actual), outstanding_reserve_cny=str(pending_reserve),
                   diagnostic_completed=stats['diagnostic_completed'], quality=stats.get('observed_quality'),
                   cross=stats['cross'], repeat=stats['repeat'], coverage=stats['coverage'],
                   selection=stats['selection'], exposure_exclusions=stats['exposure_exclusions'],
                   execution_hold=report.load(run / 'execution-hold.json', None),
                   cases=rows)
    (run / '真实分歧摘要.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n', 'utf-8')
    lines = ['# 真实调用：标签分歧与重复摘要', '', f'快照UTC：{now}。', '',
             ('**GLM继续暂停；已记录Qwen/DeepSeek两轮独立续测授权，实际是否运行/完成以账本为准。历史中断请求远端未知，不重发。见两模型两轮续测.md。**' if continuation else '**执行已暂停：GLM参数执行/usage语义待核验，不能继续提交；进程终止时submitted请求远端结果未知，不重发。见 execution-hold.json 与 参数异常与暂停记录.md。**' if summary['execution_hold'] else '执行状态以账本与本目录README.md所链接的分阶段结果为准。'), '',
             f"已提交 {len(entries)}，状态 {json.dumps(summary['statuses'], ensure_ascii=False)}；正式诊断已保存 {stats['diagnostic_completed']}/360。",
             f'已返回用量的保守公开费率估算 CNY {actual}；尚无已知费用请求的管理预留 CNY {pending_reserve}。不是平台实扣或余额。', '',
             'sanity不进入分歧统计。空答/拒绝/非法标签不是无毒、不是一致；证据非逐字标志独立保留，不否定合法标签本身。没有读取参考标签来判模型错误。', '',
             '## 分层三方标签分歧（每轮独立描述，不能当两倍独立样本）', '',
             '|任务|层|轮次|分歧/完整三方轮次|比例|', '|---|---|---|---|---|']
    question_lines = ['## 题目数（与调用次数分开）', '',
                      '|任务|已开始/计划不同题目|Qwen/DeepSeek两轮完整题|其中两模型分歧题|任一可比模型分歧题|',
                      '|---|---|---|---|---|']
    for q in question_counts:
        question_lines.append(f"|{q['task']}|{q['started_distinct_questions']}/{q['expected_distinct_questions']}|{q['qwen_deepseek_both_rounds_complete']}|{q['qwen_deepseek_disagreement_cases']}|{q['any_observed_model_disagreement_cases']}|")
    question_lines += ['', '两轮为同题重复，不是两倍独立题数。GLM未返回/无有效标签不当一致；历史未知不补测。', '']
    lines[4:4] = question_lines
    for r in stats['cross']:
        if r['comparison'] == 'trio':
            ratio = f"{100*r['rate']:.1f}%" if r['rate'] is not None else '未定义'
            lines.append(f"|{r['task']}|{r['sampling']}|{r['round']}|{r['numerator']}/{r['denominator'] if r['denominator'] is not None else '无分母'}|{ratio}|")
    lines += ['', '定向boundary和random分开，不能用合并比例宣称全数据集分歧发生率。', '',
              '## 两两标签分歧（每对使用自己的合法标签分母）', '',
              '|任务|层|轮次|模型对|分歧/可比案例|', '|---|---|---|---|---|']
    for r in stats['cross']:
        if r['comparison'] != 'trio':
            lines.append(f"|{r['task']}|{r['sampling']}|{r['round']}|{r['comparison']}|{r['numerator']}/{r['denominator'] if r['denominator'] is not None else '无分母'}|")
    lines += ['', '## 同模型两轮标签变化', '',
              '|任务|层|模型|变化/两轮均有效案例|', '|---|---|---|---|']
    for r in stats['repeat']:
        lines.append(f"|{r['task']}|{r['sampling']}|{r['model']}|{r['numerator']}/{r['denominator'] if r['denominator'] is not None else '无分母'}|")
    lines += ['', '## 标签覆盖（两轮合计请求数，不是独立案例数）', '',
              '|任务|层|模型|已保存/计划|合法标签|已保存但无有效标签|', '|---|---|---|---|---|---|']
    groups = {}
    for r in stats['coverage']:
        counts = groups.setdefault((r['task'], r['sampling'], r['model']), [0, 0, 0])
        counts[0] += r['completed']
        counts[1] += r['expected']
        counts[2] += r['label_valid']
    for (task, sampling, model), (completed, expected, valid) in groups.items():
        lines.append(f'|{task}|{sampling}|{model}|{completed}/{expected}|{valid}|{completed-valid}|')
    lines += ['', '## 独立审核材料准备（不是已经完成真人审核）', '']
    for r in stats['selection']:
        lines.append(f"- {r['task']}：{r['selected']}/{r['target']}，分歧{r['disagreement']}、一致{r['agreement']}，状态{r['status']}；排除聊天提前暴露案例{r['excluded_exposure']}条。")
    lines += ['', '已暴露案例仍保留在诊断统计中，不因页面隐藏而恢复盲态。不足12则pending，不以暴露案例回填。', '',
              '## 全部60条诊断候选当前标签（每格：第一轮 / 第二轮）', '',
              '|任务/案例|层|Qwen|DeepSeek|GLM|观察|', '|---|---|---|---|---|---|']
    for row in rows:
        notes = []
        if row['complete_trio_disagreement_rounds']:
            notes.append('三方分歧R' + ','.join(map(str, row['complete_trio_disagreement_rounds'])))
        elif row['available_pair_disagreement_rounds']:
            notes.append('可比模型分歧R' + ','.join(map(str, row['available_pair_disagreement_rounds'])))
        if row['repeat_changed']:
            notes.append('重复变化:' + ','.join(row['repeat_changed']))
        cells = [' / '.join(row['labels'][a]) for a in aliases]
        lines.append('|' + '|'.join([row['id'], row['sampling']] + cells + ['；'.join(notes) or '—']) + '|')
    lines += ['', '## 真实分歧案例与简短依据', '', '以下原文及答案来自已保存实际响应；原因只是待人工检查的切入点，不自动断言主观性或哪方正确。']
    examples = [r for r in rows if r['available_pair_disagreement_rounds']]
    for task in ('SocialTC', 'ToxiCN'):
        picked = [r for r in examples if r['task'] == task][:3]
        if not picked:
            lines += ['', f'### {task}', '', '当前快照尚无至少两个合法标签彼此不同的案例；不报告零分歧结论。']
        for row in picked:
            c = next(c for c in cases if c['id'] == row['id'])
            lines += ['', '### ' + row['id'], '', '**原文**', '', c['text'], '', '**实际标签与简短依据**', '']
            for a in aliases:
                for rd in (1, 2):
                    r = slots.get((row['id'], a, rd))
                    if not r or not r['completed']:
                        continue
                    v = r.get('answer')
                    if v:
                        lines.append(f"- {a} R{rd}：**{v['label']}**；{v.get('reason', '')}（质量标志：{', '.join(r['issues']) or '无'}）")
                    else:
                        lines.append(f"- {a} R{rd}：无有效标签；质量标志：{', '.join(r['issues'])}。")
    lines += ['', '## 人工后续', '', '完整诊断与随机层完成后，每任务优先8分歧+4一致生成盲审。用户先独立判断，再看匿名理由并确认问题/家族。确认前不把参考失配当错误，不代填8例/两家族门槛，不自动开展B/C。', '']
    (run / '真实分歧摘要.md').write_text('\n'.join(lines), 'utf-8')
    print(json.dumps({k: summary[k] for k in ('attempted', 'statuses', 'diagnostic_completed', 'estimated_returned_cost_cny')}, ensure_ascii=True))


if __name__ == '__main__':
    main()
