"""Render saved short answers for human comparison; no API, key, reference or judge."""
import argparse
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


DEFAULT = Path('F:/HAIscope/50-实验/实验数据/2026-11-09-ToxiCN-SocialTC多模型诊断')


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def quote(text):
    return '\n'.join('> ' + line for line in str(text).splitlines())


def answer(lines, title, value, issues):
    lines.extend(['#### ' + title, '', '**标签**：' + str(value['label']), '',
                  '**简短理由（保存的回答，不是内部推理）**', '', quote(value['reason']), '',
                  '**证据**', ''])
    evidence = value.get('evidence')
    if isinstance(evidence, list):
        lines.extend(quote(s) + '\n' for s in evidence)
    else:
        lines.append('证据字段不合法；原样值：' + json.dumps(evidence, ensure_ascii=False))
    if 'target' in value:
        lines.extend(['', '**对象字段**：' + str(value['target'])])
    lines.extend(['', '**质量标记**：' + (', '.join(issues) if issues else '无记录标记'), ''])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, default=DEFAULT)
    args = parser.parse_args()
    run = active_path(args.run)
    segment = run / 'all-model-repeat-v1'
    report = load(segment / 'report.json')
    manifest = load(segment / 'manifest.json')
    data = load(segment / 'paired-review.json')
    if (report['new_calls'] != len(manifest['jobs']) or
            report['statuses'] != {'returned': len(manifest['jobs'])}):
        raise SystemExit('All selected repeats must have saved returns before rendering.')
    pairs = {(p['case_id'], p['model']): p for p in data['pairs']}
    cases = {x['id']: x for x in load(run / 'cases.json')}
    lines = ['# 各模型与自己上次回答的对照：独立判断后再读', '',
             '本文件含模型答案。先完成01原文与指南的独立判断，再打开此文件。', '',
             '模型每次均独立回答，未看到自己的前次答案或另一模型答案。模型A为Qwen，模型B为DeepSeek；'
             '此文件仅隐藏阅读时的别名，不构成随机分配或恢复盲态。', '',
             '“上次”固定为该模型在新增调用前最新的合法标签轮次，故不同模型的基线轮次未必相同。'
             '新调用是同一题的追加测量，不是新增独立题。', '',
             '标签是否变化可直接核对；理由字符串不同不是语义变化。请比较原文证据、指南条件、'
             '事实假设与推论是否实质兼容。没有自动正确性、能力不足或主观性裁决。', '']
    for number, chosen in enumerate(manifest['selected_cases'], 1):
        cid = chosen['case_id']
        case = cases[cid]
        lines.extend([f'## {number:02d} · {cid}', '',
                      f'任务：{case["task"]}；原抽样方式：{case["sampling_type"]}。', '',
                      '### 原文（核对用）', '', quote(case['text']), ''])
        for alias, name in [('qwen', '模型A'), ('deepseek', '模型B')]:
            p = pairs[(cid, alias)]
            before, after = p['before'], p['after']
            lines.extend(['### ' + name + ' · 与自己比较', '',
                          '基线请求：`' + before['request_id'] + '`；新增请求：`' + p['new_request_id'] + '`。', '',
                          '**标签变化**：' + ('是' if p['label_changed'] else '否') + '。', ''])
            answer(lines, '追加前最新合法回答', before['value'], before['issues'])
            answer(lines, '本次新增独立回答', after['value'], after['issues'])
            lines.extend(['**理由实质比较（人工待填）**', '',
                          '- 是否仍用同一原文事实和指南条件：',
                          '- 只是措辞变化，还是证据/规则/推断变化：',
                          '- 标签与理由是否一致，理由前后是否兼容：', ''])
        lines.extend(['### 跨模型原因核查（待人工判断，可多原因）', '',
                      '- 明确事实误读或指南执行问题及证据：',
                      '- 指南边界或优先级缺口及证据：',
                      '- 多种有依据解释的支持/反证：',
                      '- 信息缺失、输出质量或未决：', ''])
    target = run / '全模型复测阅读-v1' / '04-本次与上次答案对照-判断后读.md'
    text = '\n'.join(lines) + '\n'
    with target.open('x', encoding='utf-8', newline='\n') as handle:
        handle.write(text)
    print(json.dumps({'written': str(target), 'different_questions': len(manifest['selected_cases']),
                      'model_answer_pairs': len(pairs), 'network': False,
                      'human_judgments_filled': False}, ensure_ascii=True))


if __name__ == '__main__':
    main()
