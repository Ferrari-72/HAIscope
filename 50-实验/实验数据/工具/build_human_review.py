"""Build one local reading flow from saved answers; no credentials, network or references."""
import argparse
import importlib.util
import json
import re
from pathlib import Path

_path_spec = importlib.util.spec_from_file_location('human_review_paths',
                                                 Path(__file__).with_name('experiment_paths.py'))
_paths = importlib.util.module_from_spec(_path_spec)
_path_spec.loader.exec_module(_paths)

RUN_NAME = '2026-11-09-ToxiCN-SocialTC多模型诊断'
DEFAULT_RUN = _paths.PHYSICAL_ROOT / RUN_NAME
BASE = _paths.PHYSICAL_ROOT.relative_to(_paths.PROJECT_ROOT).as_posix() + '/' + RUN_NAME


def read(path):
    return json.loads(_paths.active_path(path).read_text(encoding='utf-8'))


def quote(value):
    return '\n'.join('> ' + line for line in str(value).splitlines())


def build(run):
    run = _paths.active_path(run)
    spec = importlib.util.spec_from_file_location('human_reader_validation',
                                                Path(__file__).with_name('render_kimi_screening_review.py'))
    renderer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(renderer)
    # Validate all sixty saved answer sets against sealed history before selecting.
    renderer.build(run)
    pairs = read(run / 'kimi-screen-continuation-v1/paired-review.json')['pairs']
    cases = {c['id']: c for c in read(run / 'cases.json')}
    exposed = {e['case_id'] for e in read(run / 'user-exposure.json')['records']}
    selected = [p for p in pairs if set(p['answers']) == {'qwen', 'deepseek', 'kimi'}
                and len({a['label'] for a in p['answers'].values()}) > 1]
    assert len(selected) == 18
    selected.sort(key=lambda p: (cases[p['case_id']]['task'], cases[p['case_id']]['sampling_type'], p['case_id']))
    c = renderer.r.config(run)
    entries = {e['request_id']: e for e in renderer.r.ledger(c)['entries']}
    repeats = read(run / 'all-model-repeat-v1/paired-review.json')['pairs']
    requests = {q['id']: q for q in read(run / 'requests.json')}
    first = ['---', 'title: 原文与指南', 'tags: [实验/人工审核]', '---', '', '# 原文与指南', '',
             '先读本页，在[[50-实验/人工审核/人工记录|唯一人工记录]]中保存判断，再打开答案页。', '',
             '## 指南（各只有一个冻结来源）', '',
             f'- [[{BASE}/guides/ToxiCN|ToxiCN完整指南]]',
             f'- [[{BASE}/guides/SocialTC|SocialTC完整指南]]', '',
             '以下为分歧选择的研究性优先队列，不是随机代表样本，也不是新增未见测试。已暴露题不能恢复为盲审；“未记录暴露”不保证从未看过。', '']
    answers = ['---', 'title: 答案对照（判断保存后读）', 'tags: [实验/人工审核]', '---', '',
               '# 答案对照：独立判断保存后读', '',
               '这里仅有最终回答的短理由和证据，不是内部推理。不加载参考标签；多数、一致或稳定均不证明正确。', '',
               'Qwen、DeepSeek为历史独立测量，Kimi为后续独立测量；每次请求不见其他答案。Kimi仅R1，不能评价自身稳定性。', '',
               '原文不重复，按题ID回到[[50-实验/人工审核/原文与指南|原文页]]。追加复测按该模型固定前次基线比较；不是新增独立题。', '']
    records = ['---', 'title: 人工记录', 'tags: [实验/人工审核]', '---', '', '# 唯一人工记录', '',
               '所有字段待本人填写，没有已确认案例。分歧选择不等于正式六标签队列资格。', '',
               '先保存“揭示前”，再查看答案；揭示后追加，不覆盖原判断。允许未决、多原因、合理多解和修订。', '',
               '原因可多选：事实/规则执行问题、指南边界或优先级缺口、多种有依据解释、知识/上下文不足、输出/证据质量问题、未决。行为维度与论文原因分类分别记录，不强制一一对应。', '']
    for p in selected:
        cid = p['case_id']; case = cases[cid]
        exposure = '已有答案暴露记录，不能称盲审' if cid in exposed else '未记录暴露（不保证未接触）'
        sampling = '随机抽样题' if case['sampling_type'] == 'random' else '定向边界候选题'
        first += ['## ' + cid, '', f'任务：{case["task"]}；原抽样：{sampling}；{exposure}。', '', quote(case['text']), '']
        records += ['## ' + cid, '', '### 揭示前（先保存）', '',
                    '- 审核人 / 时间 / 保存时间：', '- 独立标签、合理多解或未决：',
                    '- 逐字原文证据 / 指南条款：', '- 缺失上下文 / 自述既往暴露及时间：', '',
                    '### 揭示后（追加，不覆盖）', '',
                    '- 原判断保留或修订 / 支持与反证：', '- 原因（可多选，含未决）：',
                    '- 行为维度 / 论文原因原分类（分别填）：', '- 可判 / 可指导 / 本人确认家族及依据：',
                    '- 本人confirmed（待实际确认，不预勾选）/ 确认时间：', '']
        answers += ['## ' + cid, '']
        for alias in ('qwen', 'deepseek', 'kimi'):
            rid = f'{cid}--{alias}--r1'
            answers += render_answer(alias + ' · 原R1', rid, p['answers'][alias], entries[rid].get('issues', []))
        for alias in ('qwen', 'deepseek'):
            rid = f'{cid}--{alias}--r2'
            entry = entries.get(rid)
            if entry is None:
                answers += ['### ' + alias + ' · 原R2', '', '未提交，无答案；不当作一致。', '']
                continue
            if entry['status'] != 'returned' or entry.get('usage_valid') is not True:
                answers += ['### ' + alias + ' · 原R2', '', '无合法可比答案；状态：' + entry['status'] + '。', '']
                continue
            segment = entry.get('execution_segment')
            folder = run / segment if segment == 'all-model-repeat-v1' else run
            raw = read(folder / 'raw' / (rid + '.json'))
            request = requests[rid]
            if renderer.k.a.response_label(raw, request, c) is None:
                answers += ['### ' + alias + ' · 原R2', '', '返回无合法标签；不补造答案。', '']
                continue
            value = renderer.r.parse(raw, request, c)[0]
            answers += render_answer(alias + ' · 原R2', rid, value, entry.get('issues', []))
        for pair in repeats:
            if pair['case_id'] != cid:
                continue
            before = pair['before']; after = pair['after']
            if before['round'] not in (1, 2):
                answers += render_answer(pair['model'] + ' · 追加前固定基线 R' + str(before['round']),
                                         before['request_id'], before['value'], before.get('issues', []))
            if not pair['new_request_id'].endswith('--r2'):
                answers += render_answer(pair['model'] + ' · 追加复测', pair['new_request_id'],
                                         after['value'], after.get('issues', []))
    full = '\n'.join(answers)
    return {'原文与指南.md': '\n'.join(first), '答案对照.md': compact_answers(full, selected),
            '人工记录.md': '\n'.join(records), '完整逐次答案.md': full}, [p['case_id'] for p in selected]


def compact_answers(full, selected):
    detail = BASE + '/human-review-derived/完整逐次答案'
    lines = ['---', 'title: 答案对照（判断保存后读）', 'tags: [实验/人工审核]', '---', '',
             '# 答案对照：独立判断保存后读', '',
             '每题只看标签轨迹和三模型原R1的原样短理由。原文见[[50-实验/人工审核/原文与指南|原文页]]；判断追加到[[50-实验/人工审核/人工记录|唯一人工记录]]。', '',
             '短理由是最终回答，不是内部推理；多数、一致或稳定不证明正确。固定模型名不是随机匿名。Kimi仅R1，不能评价自身稳定性。', '',
             f'完整逐次回答、证据、请求ID及复测理由只在[[{detail}|技术追溯页]]存一份。以下追加复测相对历史固定基线，不增加独立题数。', '']
    sections = dict(re.findall(r'^## (\S+)\n(.*?)(?=^## |\Z)', full, re.M | re.S))
    for pair in selected:
        cid = pair['case_id']
        blocks = re.findall(r'^### ([^\n]+)\n(.*?)(?=^### |\Z)', sections[cid], re.M | re.S)
        lines += ['## ' + cid, '', '| 模型 | 历次标签（按显示轮次） |', '| --- | --- |']
        flags = []
        for alias in ('qwen', 'deepseek', 'kimi'):
            trajectory = []
            for title, body in blocks:
                if not title.startswith(alias + ' · '):
                    continue
                label = re.search(r'^\*\*标签\*\*：(.+)$', body, re.M)
                value = label.group(1) if label else next(s for s in body.splitlines() if s.strip())
                trajectory.append(title.split(' · ', 1)[1] + '：' + value)
                quality = re.search(r'^\*\*质量标记\*\*：(.+)$', body, re.M)
                if quality and quality.group(1) != '无记录标记':
                    flags.append(title + '：' + quality.group(1))
            lines.append('| ' + alias + ' | ' + ' → '.join(trajectory).replace('|', '\\|') + ' |')
        lines += ['', '**原R1短理由（原样）**', '']
        for alias in ('qwen', 'deepseek', 'kimi'):
            lines += ['**' + alias + '**', '', quote(pair['answers'][alias].get('reason', '')), '']
        if flags:
            lines += ['**质量提醒**：' + '；'.join(flags), '']
        lines += [f'[[{detail}#{cid}|本题完整逐次答案与证据]]', '']
    return '\n'.join(lines)


def render_answer(title, rid, value, issues):
    return ['### ' + title, '', '请求：`' + rid + '`', '', '**标签**：' + str(value['label']), '',
            '**短理由**', '', quote(value.get('reason', '')), '', '**证据**', '',
            *[quote(e) + '\n' for e in value.get('evidence', [])],
            '**对象**：' + str(value.get('target', '未提供')), '',
            '**质量标记**：' + (', '.join(issues) if issues else '无记录标记'), '']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, default=DEFAULT_RUN)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    documents, ids = build(args.run.resolve())
    args.output.mkdir(parents=True, exist_ok=False)
    for name, text in documents.items():
        with (args.output / name).open('x', encoding='utf-8', newline='\n') as f:
            f.write(text + '\n')
    print(json.dumps({'cases': ids, 'files': len(documents), 'network': False,
                      'human_confirmed_filled': False}, ensure_ascii=True))


if __name__ == '__main__':
    main()
