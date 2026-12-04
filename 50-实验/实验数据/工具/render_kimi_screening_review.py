"""Render completed Kimi screening for local human reading. No network, key or references."""
import argparse
import importlib.util
import json
from pathlib import Path

# Central migration adapter; frozen records retain their original identity.
import importlib.util as _path_import
_path_spec = _path_import.spec_from_file_location('experiment_paths', Path(__file__).with_name('experiment_paths.py'))
_paths = _path_import.module_from_spec(_path_spec)
_path_spec.loader.exec_module(_paths)
active_path = _paths.active_path
physical_path = _paths.physical_path
run_identity = _paths.run_identity


spec = importlib.util.spec_from_file_location('kimi_reader', Path(__file__).with_name('kimi_screen_continuation.py'))
k = importlib.util.module_from_spec(spec)
spec.loader.exec_module(k)
r = k.r


def quote(text):
    return '\n'.join('> ' + line for line in str(text).splitlines())


def build(run):
    run = active_path(run)
    c, _, manifest, seal = k.load(run)
    state = r.ledger(c)
    k.validate(run, manifest, seal, state, diagnostic=True)
    report = r.read(k.out(run) / 'report.json')
    data = r.read(k.out(run) / 'paired-review.json')
    original = r.read(k.k.out(run) / 'manifest.json')
    entries = state['entries'][k.BASELINE_COUNT:]
    r.require(len(entries) == 35 and all(k.a.new_ok(e) for e in entries)
              and report['new_calls'] == 35 and report['kimi_calls'] == 66
              and report['new_statuses'] == {'returned': 35}
              and report['stage_calls'] == {'remaining': 35}
              and report['baseline_entries_digest'] == manifest['baseline_entries_digest'],
              'All 35 legal continuation returns and the merged Kimi report required.')
    r.require(data['status'] == 'unreviewed' and len(data['pairs']) == 60,
              'Expected sixty unreviewed saved pairs.')
    cases = {x['id']: x for x in r.read(run / 'cases.json')}
    formal = [j['request'] for j in original['jobs'] if j['request']['phase'] == 'remaining']
    paired = {p['case_id']: p for p in data['pairs']}
    r.require(len(formal) == 60 and len(paired) == 60
              and set(paired) == {q['case_id'] for q in formal}, 'Formal case IDs changed.')
    es = {e['request_id']: e for e in state['entries']}
    # Verify saved merged answers against the corresponding old/new final-answer artifacts.
    original_requests = {q['id']: q for q in r.read(run / 'requests.json')}
    for q in formal:
        expected = {}
        for alias in ('qwen', 'deepseek', 'kimi'):
            rid = f'{q["case_id"]}--{alias}--r1'
            e = es.get(rid)
            if not e or e['status'] != 'returned' or e.get('usage_valid') is not True:
                continue
            if alias == 'kimi' and not k.a.new_ok(e):
                continue
            request = q if alias == 'kimi' else original_requests[rid]
            folder = (k.out(run) if e.get('execution_segment') == k.SEGMENT else k.k.out(run)) if alias == 'kimi' else run
            raw = r.read(folder / 'raw' / (rid + '.json'))
            if k.a.response_label(raw, request, c) is not None:
                expected[alias] = r.parse(raw, request, c)[0]
        r.require(paired[q['case_id']]['answers'] == expected, 'Saved paired answers changed or include an invalid response.')
    first = ['# 先读原文与指南，再独立判断', '',
             '本文件不包含逐题模型标签、理由或参考答案。原60题全部保留，不按Kimi分歧挑选。', '',
             '这些题部分已在旧实验阅读或聊天中暴露；不保证从未看过，不称独立盲样本。', '']
    for task in r.TASKS:
        first += ['## ' + task + ' · 本地冻结指南', '',
                  (run / 'guides' / (task + '.md')).read_text(encoding='utf-8'), '']
    blank = ['# 人工独立判断空表', '',
             '先看01并填写，再看03答案。允许多原因及未决；没有自动confirmed。', '',
             '|题ID|独立标签或未决|原文证据|指南条件|缺失上下文|曾看过答案及时间|',
             '|---|---|---|---|---|---|']
    after = ['# 三模型R1标签、简短理由及证据：独立判断后读', '',
             '模型A=Qwen、模型B=DeepSeek、模型C=Kimi；固定映射不是随机匿名分配。', '',
             '均为各模型第一轮；Qwen/DeepSeek来自历史测量，Kimi来自本次独立请求。'
             '每次均不见其他模型、自己旧答案或参考标签。非同时采集限制保留。', '',
             '这里仅保存最终回答中的简短理由，不是内部推理。多数、一致、持续分歧均不判正确；'
             '缺失回答不算一致。一轮Kimi不能评价其自身稳定性。', '']
    answer_count = 0
    for number, q in enumerate(formal, 1):
        cid = q['case_id']
        case = cases[cid]
        heading = f'## {number:02d} · {cid}'
        source = '随机抽样题' if case['sampling_type'] == 'random' else '定向边界候选题'
        first += [heading, '', f'任务：{case["task"]}；抽样：{source}。', '', quote(case['text']), '',
                  '- 我的独立标签/未决：', '- 证据与指南条件：', '- 缺失信息：', '']
        blank.append(f'|{cid}||||||')
        p = paired[cid]
        after += [heading, '', f'任务：{case["task"]}；抽样：{source}。', '',
                  '### 原文', '', quote(case['text']), '']
        for alias, name in [('qwen', '模型A'), ('deepseek', '模型B'), ('kimi', '模型C')]:
            rid = f'{cid}--{alias}--r1'
            after += ['### ' + name, '', '请求：`' + rid + '`。', '']
            value = p['answers'].get(alias)
            if value is None:
                entry = es.get(rid, {})
                flags = ', '.join(entry.get('issues', [])) or '无记录标记'
                after += ['无可比合法标签；状态：' + entry.get('status', '未尝试') +
                          '；质量标记：' + flags + '。不填一致、不补造理由、不重试未知。', '']
                continue
            answer_count += 1
            after += ['**标签**：' + str(value['label']), '', '**简短理由**', '', quote(value['reason']), '',
                      '**证据**', '']
            after += [quote(s) + '\n' for s in value.get('evidence', [])]
            if 'target' in value:
                after += ['**对象字段**：' + str(value['target']), '']
            issues = es[rid].get('issues', [])
            after += ['**质量标记**：' + (', '.join(issues) if issues else '无记录标记'), '']
        after += ['### 看完答案后的原因核查（待人工填写，可多原因）', '',
                  '- 原文事实误读或指南执行问题及支持/反证：',
                  '- 指南边界/优先级缺口及支持/反证：',
                  '- 多种有依据解释及必要条件：',
                  '- 上下文缺失、质量问题或未决：',
                  '- 是否可指导/行为维度/候选家族：', '']
    readme = ['# Kimi第三模型：60题阅读入口', '',
              '真实6接口检查＋60正式请求已有记录；原Kimi正式24条有效、0072截断失败，续测仅补35条未提交题。'
              '失败及历史缺失均明确留空、不入合法标签比较分母。这里只整理本地材料，不调用模型、不读密钥或参考标签，'
              '不代填真人confirmed。', '',
              '1. [[01-原文与指南-先判断]]：原指南及全部60原文，不含逐题答案。',
              '2. [[02-人工记录空表]]：先记录自己的判断；信息不足可未决。',
              '3. [[03-三模型答案对照-判断后读]]：三模型第一轮标签、简短理由、证据和质量标记。', '',
              '题目来自旧样本，存在既有暴露，不能声称全部新盲样本。不是新增60个独立题。'
              '原GLM六标签正式门槛不由本材料自动替换。', '',
              '统计与限制见`../kimi-screen-continuation-v1/report.json`；原段证据在`../kimi-model-screen-v1/`，'
              '续测证据在`../kimi-screen-continuation-v1/`。']
    return {'README.md': '\n'.join(readme), '01-原文与指南-先判断.md': '\n'.join(first),
            '02-人工记录空表.md': '\n'.join(blank), '03-三模型答案对照-判断后读.md': '\n'.join(after)}, answer_count


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', type=Path, default=r.DEFAULT_RUN)
    args = p.parse_args()
    run = active_path(args.run)
    c, _ = r.package(run)
    with r.locked(c['global_ledger']):
        documents, count = build(run)
        target = run / 'Kimi三模型阅读-v1'
        target.mkdir(exist_ok=False)
        for name, text in documents.items():
            with (target / name).open('x', encoding='utf-8', newline='\n') as f:
                f.write(text + '\n')
    print(json.dumps({'written_files': len(documents), 'different_formal_questions': 60,
                      'legal_answers': count, 'network': False, 'human_confirmed_filled': False}, ensure_ascii=False))


if __name__ == '__main__':
    main()
