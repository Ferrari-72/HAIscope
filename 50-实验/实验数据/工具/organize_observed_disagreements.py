"""Offline supplementary reading pack; not the formal six-label review queue."""
import importlib.util
import json
from collections import Counter
from datetime import datetime, timezone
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


def block(text):
    fence = '```'
    while fence in text:
        fence += '`'
    return fence + '\n' + text + '\n' + fence


def main():
    run = RUN
    load = lambda p: json.loads(p.read_text('utf-8'))
    snapshot = load(run / '真实分歧摘要.json')
    cases = {c['id']: c for c in load(run / 'cases.json')}
    requests = {(r['case_id'], r['alias'], r['round']): r for r in load(run / 'requests.json')}
    exposed = {r['case_id'] for r in load(run / 'user-exposure.json')['records']}
    rows = [r for r in snapshot['cases']
            if all(v not in ('待返回', '无有效标签') for a in ('qwen', 'deepseek') for v in r['labels'][a])
            and any(r['labels']['qwen'][k] != r['labels']['deepseek'][k] for k in (0, 1))]
    assert Counter(r['task'] for r in rows) == {'ToxiCN': 2, 'SocialTC': 6}
    assert len(rows) == 8 and all(r['sampling'] == 'boundary' for r in rows)
    spec = importlib.util.spec_from_file_location('report', Path(__file__).with_name('report_multimodel_diagnostic.py'))
    report = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(report)
    # response() reads only this request's files; analyze() is deliberately NOT called
    # because reference labels are irrelevant to this supplementary pack.
    answers = {}
    for row in rows:
        cid = row['id']
        answers[cid] = []
        for alias in ('qwen', 'deepseek', 'glm'):
            for rd in (1, 2):
                result = report.response(run, requests[cid, alias, rd], cases[cid])
                if alias != 'glm':
                    assert result['label_valid'] and result['answer']['label'] == row['labels'][alias][rd - 1]
                answers[cid].append(dict(model=alias, round=rd, request_id=requests[cid, alias, rd]['id'], **result))
    out = run / '分歧整理-v1'
    if out.exists():
        assert out.is_dir() and not any(out.iterdir()), 'Refuse to overwrite an existing reading pack'
    else:
        out.mkdir()
    def write(name, text):
        with (out / name).open('x', encoding='utf-8') as f:
            f.write(text.rstrip() + '\n')
    base = '50-实验/实验数据/2026-11-09-ToxiCN-SocialTC多模型诊断/分歧整理-v1/'
    def link(name, label):
        return '[[' + base + name + '|' + label + ']]'
    def front(title):
        return '---\ntitle: ' + title + '\ntags:\n  - 研究/分歧诊断\nstatus: supplementary-not-formal-review\n---\n\n'
    def reading(exposure):
        picked = [r for r in rows if (r['id'] in exposed) == exposure]
        title = '已暴露案例回顾' if exposure else '先独立判断：不含模型答案'
        parts = [front(title), '# ' + title, '',
                 '> [!warning] 范围',
                 '> 这是基于已观察两模型分歧选出的补充阅读材料，不是随机盲测，也不是正式六标签齐全审核队列。知道案例由分歧筛选本身可能影响判断。未改正式协议、不计入confirmed门槛。', '',
                 ('这两例已在聊天展示模型答案，后续判断不能称盲审。' if exposure else '当前聊天暴露记录未记载以下六例的模型答案；不能保证你从未自行查看其他结果文件。请先写判断与依据，再打开答案册。'), '',
                 '统一记录：标签或合理多解；逐字原文证据；指南条款；缺少的上下文/知识；可判/未决。先不要猜模型选了什么。', '']
        for row in picked:
            c = cases[row['id']]
            parts += ['## ' + c['id'], '', '**任务**：' + c['task'] + '；**样本层**：' + c['sampling_type'], '',
                      '### 完整原文', '', block(c['text']), '',
                      '### 本次调用使用的完整指南', '',
                      block((run / 'guides' / (c['task'] + '.md')).read_text('utf-8')), '',
                      '### 独立判断（尚未填写）', '',
                      '- 我的标签/合理多解：', '- 原文依据：', '- 指南条款：', '- 是否缺上下文/专业知识：', '- 可判或未决及原因：', '']
        return '\n'.join(parts)
    write('01-先独立判断.md', reading(False))
    write('02-已暴露案例回顾.md', reading(True))
    parts = [front('实际模型答案：独立判断后打开'), '# 实际模型答案：独立判断后打开', '',
             '> [!warning] 打开此文件即会看到实际答案',
             '> 请先完成01中的个人判断。此文件明确列出模型身份，不是匿名正式审核页；不要把它的阅读当作正式盲审。参考标签未读取、未写入。', '',
             '模型简短reason是待检验说明，不是模型真实因果机制。evidence按实际响应保留；非逐字标志不自动否定合法标签。GLM无标签不补成无毒或一致。', '']
    for row in rows:
        cid = row['id']
        parts += ['## ' + cid, '', '**层**：' + row['sampling'] + '；**此前聊天暴露**：' + ('是' if cid in exposed else '未记录'), '',
                  '|模型|第一轮|第二轮|', '|---|---|---|']
        parts += ['|' + a + '|' + '|'.join(row['labels'][a]) + '|' for a in ('qwen', 'deepseek', 'glm')]
        for a in answers[cid]:
            parts += ['', '### ' + a['model'] + ' R' + str(a['round']), '',
                      '- 请求：`' + a['request_id'] + '`',
                      '- completed / strict_valid / label_valid：' + str(a['completed']) + ' / ' + str(a['valid']) + ' / ' + str(a['label_valid']),
                      '- 质量标志：' + (', '.join(a['issues']) or '无'), '',
                      block(json.dumps(a['answer'], ensure_ascii=False, indent=2))]
        parts += ['', '### 揭示后比较（由用户填写）', '', '- 两方究竟分歧在哪条判断标准：', '- 是明确规则执行、范围/优先级、证据不足，还是其他：', '- 我会维持或修改原判断及理由：', '- 若要指导，想澄清什么；是澄清原规则还是改变任务政策：', '- 仍未决的问题：', '']
    write('03-模型答案-判断后打开.md', '\n'.join(parts))
    template = [front('人工记录空表'), '# 人工记录空表', '',
                '以下全部为空模板，不是已完成的用户判断。此补充阅读不自动进入正式review会话或8例/两家族门槛。未测量实际用时，不填0冒充测量。', '',
                '|案例|聊天曾暴露|先独立判断/依据|揭示后的比较|可判/未决|可指导问题|本人确认家族|实际用时（未测量留空）|',
                '|---|---|---|---|---|---|---|---|']
    template += ['|' + r['id'] + '|' + ('是' if r['id'] in exposed else '未记录') + '|||||||' for r in rows]
    write('04-人工记录空表.md', '\n'.join(template))
    manifest = dict(format_version='observed-disagreement-reading-1', created_at_utc=datetime.now(timezone.utc).isoformat(),
                    source_snapshot_at_utc=snapshot['snapshot_at_utc'], source_diagnostic_completed=snapshot['diagnostic_completed'],
                    selection='Qwen and DeepSeek both rounds label_valid; at least one round different',
                    status='supplementary_reading_not_formal_review', reference_labels_read=False,
                    model_calls=0, user_judgments_recorded=0,
                    counts=dict(Counter(r['task'] for r in rows)),
                    strata=dict(Counter(r['sampling'] for r in rows)),
                    not_exposed_in_chat_count=sum(r['id'] not in exposed for r in rows),
                    exposed_in_chat_count=sum(r['id'] in exposed for r in rows),
                    cases=[dict(id=r['id'], task=r['task'], sampling=r['sampling'], exposed_in_chat=r['id'] in exposed) for r in rows])
    write('manifest.json', json.dumps(manifest, ensure_ascii=False, indent=2))
    readme = [front('已有真实分歧整理：阅读顺序'), '# 已有真实分歧整理：阅读顺序', '',
              '## 这次整理了什么', '',
              '- 来源：已保存172次正式诊断响应；不是172个独立案例，也不是完成360次。',
              '- 两模型两轮完整且至少一轮标签不同：ToxiCN 2例、SocialTC 6例，共8例，全部为boundary定向样本。',
              '- 6例未在当前聊天记录提前展示模型答案，2例已展示；分开阅读。不保证用户未自行看过其他结果。',
              '- 不新增调用，不读取参考答案，不修改正式审核门槛，不代填判断/confirmed/家族/用时。', '',
              '## 建议阅读顺序', '',
              '1. ' + link('01-先独立判断', '先看6例的原文和完整指南，记录自己的判断') + '。',
              '2. ' + link('03-模型答案-判断后打开', '完成后再看模型答案、原样证据与质量警告') + '。',
              '3. ' + link('02-已暴露案例回顾', '另看2例已暴露案例，明确不称盲审') + '。',
              '4. ' + link('04-人工记录空表', '将自己的判断与揭示后比较记录到空表') + '。', '',
              '## 研究边界', '',
              '这是补充阅读，不替代原review/index.html的正式六标签队列。因按分歧筛选且无一致对照，不可用作发生率、正确率或指导效果评估；知道选例标准也可能影响判断。正式队列仍ToxiCN3/12、SocialTC2/12 pending。', '',
              '先确认分歧是否值得指导：是明确条款没执行，还是类别定义/优先级不够清楚，或需要额外知识/上下文。多个原因可并存，合理多解只是候选解释，不自动成立。', '',
              'GLM参数核验与未知请求处理独立继续，暂停不影响阅读已有真实结果。没有达到用户确认门槛之前，不启动B/C。', '',
              '如需直接阅读整理者的逐例线索，稍后另见05；其中会暴露模型答案，不能先看再声称独立判断。']
    write('README.md', '\n'.join(readme))
    print(json.dumps(manifest, ensure_ascii=True, indent=2))


if __name__ == '__main__':
    main()
