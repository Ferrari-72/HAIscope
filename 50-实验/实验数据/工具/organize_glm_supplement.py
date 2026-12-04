"""Add offline GLM-only disagreement/repeat observations, not formal review."""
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


RUN = Path('F:/HAIscope/50-实验/实验数据/2026-11-09-ToxiCN-SocialTC多模型诊断')


def main():
    run = RUN
    spec = importlib.util.spec_from_file_location('pack', Path(__file__).with_name('organize_observed_disagreements.py'))
    pack = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pack)
    spec = importlib.util.spec_from_file_location('report', Path(__file__).with_name('report_multimodel_diagnostic.py'))
    report = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(report)
    load = lambda p: json.loads(p.read_text('utf-8'))
    cases = {c['id']: c for c in load(run / 'cases.json')}
    requests = {(r['case_id'], r['alias'], r['round']): r for r in load(run / 'requests.json')}
    snapshot = load(run / '真实分歧摘要.json')
    core = {c['id'] for c in load(run / '分歧整理-v1/manifest.json')['cases']}
    exposure = {c['case_id'] for c in load(run / 'user-exposure.json')['records']}
    rows = [r for r in snapshot['cases'] if r['id'] not in core and (r['available_pair_disagreement_rounds'] or r['repeat_changed'])]
    assert {r['id'] for r in rows} == {'SocialTC-0997', 'SocialTC-1374'}
    source = ['---', 'title: 补充观察原文：先判断', 'tags: [研究/分歧诊断]', 'status: supplementary-not-formal-review', '---', '',
              '# 补充观察原文：先判断', '',
              '这2例不在Qwen/DeepSeek分歧8例中，另保留为三方标签/两轮变化的补充现象。知道选例机制本身可能影响判断，不称随机盲测，不纳入正式confirmed门槛。', '',
              'SocialTC-1374未在当前聊天记录展示模型答案；SocialTC-0997已展示，不能再称其后续判断盲审。建议先读1374、独立判断，再打开07。', '']
    answers = ['---', 'title: 补充观察答案：判断后打开', 'tags: [研究/分歧诊断]', 'status: supplementary-not-formal-review', '---', '',
               '# 补充观察答案：判断后打开', '',
               '> [!warning] 含模型答案', '> 请先完成06中的独立判断。以下真实标签与reason不证明哪个模型正确或实际原因。GLM参数执行/用量语义未决，按实际部署响应观察而非确认关闭思考的控制实验。', '']
    for row in sorted(rows, key=lambda r: r['id'] in exposure):
        cid = row['id']
        c = cases[cid]
        source += ['## ' + cid, '', '- 任务：' + c['task'] + '；层：' + c['sampling_type'],
                   '- 聊天模型答案已暴露：' + ('是' if cid in exposure else '未记录'), '',
                   '### 完整原文', '', pack.block(c['text']), '', '### 完整指南', '', pack.block((run / 'guides' / (c['task'] + '.md')).read_text('utf-8')), '',
                   '### 独立记录（空白）', '', '- 标签/合理多解：', '- 原文证据与指南条款：', '- 缺少什么上下文或知识：', '- 可判/未决：', '']
        answers += ['## ' + cid, '', '|模型|第一轮|第二轮|', '|---|---|---|']
        answers += ['|' + a + '|' + '|'.join(row['labels'][a]) + '|' for a in ('qwen', 'deepseek', 'glm')]
        for alias in ('qwen', 'deepseek', 'glm'):
            for rd in (1, 2):
                req = requests[cid, alias, rd]
                a = report.response(run, req, c)
                assert a['label_valid']
                answers += ['', '### ' + alias + ' R' + str(rd), '', '- 请求：`' + req['id'] + '`',
                            '- 质量标志：' + (', '.join(a['issues']) or '无'), '', pack.block(json.dumps(a['answer'], ensure_ascii=False, indent=2))]
        answers += ['', '### 揭示后比较（留给用户）', '', '- 分歧对应什么判据：', '- 更像规则执行还是定义/优先级，或尚不能判断：', '- 可以用怎样的对照案例验证：', '- 可判/未决与原因：', '']
    out = run / '分歧整理-v1'
    for name, lines in [('06-补充观察原文-先判断.md', source), ('07-补充观察答案-判断后打开.md', answers)]:
        with (out / name).open('x', encoding='utf-8') as f:
            f.write('\n'.join(lines) + '\n')
    with (out / 'supplement-manifest.json').open('x', encoding='utf-8') as f:
        json.dump(dict(format_version='glm-observation-supplement-1', model_calls=0, reference_labels_read=False,
                       status='supplementary_not_formal_review',
                       cases=[dict(id=r['id'], task=r['task'], sampling=r['sampling'], exposed_in_chat=r['id'] in exposure) for r in rows]), f, ensure_ascii=False, indent=2)
        f.write('\n')
    print('Created 2 supplementary observations; no API calls or reference-label reads.')


if __name__ == '__main__':
    main()
