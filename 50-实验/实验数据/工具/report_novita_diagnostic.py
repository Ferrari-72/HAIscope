"""Score a new diagnostic batch locally; reference agreement is not correctness."""
import argparse
import collections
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


FIELDS = ['一级分类', '二级分类', '话术分析']


def load(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def canonical(value):
    if not isinstance(value, dict):
        raise ValueError('Expected object')
    if any(not isinstance(value.get(f), list) or not value[f] or not all(isinstance(x, str) and x.strip() for x in value[f]) for f in FIELDS):
        raise ValueError('Invalid image labels')
    return {f: sorted(set(x.strip() for x in value[f])) for f in FIELDS}


def report(run):
    run = active_path(run)
    manifest = load(run / 'manifest.json')
    refs = {r['id']: r for r in load(run / 'references-local-only.json')}
    rows = []
    for request in load(run / 'requests.json'):
        path = run / 'responses' / (request['id'] + '.json')
        if not path.exists():
            continue
        raw = load(path)
        body = raw.get('response', {}).get('body', raw)
        ref = refs[request['id']]
        row = {k: request[k] for k in ('id', 'task', 'source_index')}
        row.update(query=ref['query'], human_annotations=ref['human_annotations'], usage=body.get('usage'), returned_model=body.get('model'))
        if 'image_path' in ref:
            row['image_path'] = ref['image_path']
        try:
            choice = body['choices'][0]
            row['raw_output'] = choice['message']['content']
            if choice['finish_reason'] != 'stop':
                raise ValueError('Incomplete output')
            pred = json.loads(row['raw_output'])
            if request['task'] == 'ImageCI':
                value = canonical(pred)
                normalized = []
                for ann in ref['human_annotations']:
                    try:
                        normalized.append(canonical(ann))
                    except ValueError:
                        normalized.append(None)
                support = sum(value == a for a in normalized)
                row['field_support'] = {f: sum(isinstance(a.get(f), list) and value[f] == sorted(set(a[f])) for a in ref['human_annotations']) for f in FIELDS}
            else:
                value = pred.get('label')
                if value not in manifest['labels'][request['task']]:
                    raise ValueError('Unknown label')
                support = sum(value == a for a in ref['human_annotations'])
            row.update(valid=True, prediction=pred, support=support, agreement_at_2=support >= 2, diagnostic_status='reference_match' if support >= 2 else 'unreviewed_reference_nonmatch_not_confirmed_error')
        except (ValueError, KeyError, TypeError, IndexError) as exc:
            row.update(valid=False, parse_error=str(exc), agreement_at_2=None)
        rows.append(row)
    summary = {}
    for task in manifest['tasks']:
        subset = [r for r in rows if r['task'] == task]
        summary[task] = {'planned': 10, 'returned': len(subset), 'valid': sum(r['valid'] for r in subset), 'agreement_at_2': sum(r.get('agreement_at_2') is True for r in subset), 'nonmatch_indices': [r['source_index'] for r in subset if r.get('agreement_at_2') is False]}
    save(run / 'scored-records.json', rows)
    save(run / 'summary.json', summary)
    ledger = load(run / 'ledger.json') if (run / 'ledger.json').exists() else {}
    lines = ['# 三任务新增诊断补测', '', 'Novita `qwen/qwen3.5-397b-a17b`；原指南；每任务10条、单轮、固定种子随机抽样。文本模型不同于历史Dragon批次，结果不合并估计；本批不是A/B/C效果试验。', '', '|任务|收到/计划|格式有效|至少两份完整参考支持|参考失配|', '|---|---:|---:|---:|---:|']
    for task, s in summary.items():
        lines.append(f"|{task}|{s['returned']}/10|{s['valid']}|{s['agreement_at_2']}|{len(s['nonmatch_indices'])}|")
    lines += ['', '参考一致性不等于独立专家准确率；未命中不是已裁决错误。样本来自排除历史暴露与预留留出后的池，不代表完整任务总体。文本近重复及图像完全重复已排除，图像语义家族未作独立审核。', '', '## 费用与状态', '', '本批账本（只含新批准的1美元批次，不代表账户余额或历史总费用）：', '```json', json.dumps(ledger, ensure_ascii=False, indent=2), '```', '', '## 逐条结果']
    for row in rows:
        lines += ['', f"### {row['task']} {row['source_index']:04d}", '', f"格式有效：{row['valid']}；完整答案参考支持：{row.get('support', '未评估')} / 5。"]
        if 'field_support' in row:
            lines += ['', '逐字段支持：' + json.dumps(row['field_support'], ensure_ascii=False)]
        if 'image_path' in row:
            lines += ['', f"![原图](../../30-数据/ANT-A/{row['image_path']})"]
        else:
            lines += ['', '原文：', '', '> ' + row['query'].replace('\n', '\n> ')]
        lines += ['', '模型输出：', '```json', json.dumps(row.get('prediction', row.get('raw_output')), ensure_ascii=False, indent=2), '```', '', '五人原始参考：', '```json', json.dumps(row['human_annotations'], ensure_ascii=False, indent=2), '```']
    (run / '试跑报告.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(json.dumps(summary, ensure_ascii=True, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, required=True)
    report(active_path(parser.parse_args().run))
