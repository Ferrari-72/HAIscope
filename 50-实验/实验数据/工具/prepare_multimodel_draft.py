"""Prepare auditable offline drafts; never confirm unknown billing bounds or call APIs."""
import argparse
import hashlib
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



ROOT = Path('F:/HAIscope')
RUN = ROOT / '50-实验/实验数据/2026-11-09-ToxiCN-SocialTC多模型诊断'


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_new(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    # Drafts are versioned rather than silently replacing earlier preparation.
    with path.open('x', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write('\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, default=RUN)
    args = parser.parse_args()
    run = active_path(args.run)
    spec = importlib.util.spec_from_file_location('diagnostic_runner', Path(__file__).with_name('multimodel_diagnostic.py'))
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    checked = datetime.now(timezone.utc).isoformat()
    labels = ['政策法规', '行业规范', '生活常识', '百科知识', '统计数据', '时效资讯', '标准流程', '场景化指南', '操作教程', '攻略教程', '问答对话', '点评评价', '案例报告', '观点洞察', '解决方案']
    models = []
    for alias, model_id, input_rate, output_rate, cache, context in [
        ('qwen', 'Qwen/Qwen3.8-27B', '3', '12', None, 262144),
        ('deepseek', 'deepseek-ai/DeepSeek-V4.1-Flash', '2', '8', '0.04', 1048576),
        ('glm', 'zai-org/GLM-5.3-Flash', '0.8', '2.8', '0.23', 1048576),
    ]:
        models.append({
            'alias': alias, 'id': model_id,
            'parameters': {'temperature': 0, 'max_tokens': 2048, 'response_format': {'type': 'json_object'}},
            'reasoning_mode': 'provider_default_not_yet_verified_per_model',
            'max_billable_tokens': None, 'max_reasoning_tokens': None,
            'published_context_tokens_not_billing_bound': context,
            'billing_bounds_confirmed': False,
            'billing_bounds_source': None,
            'billing_context_includes_output_and_thinking_confirmed': False,
            'per_call_reserve_cny': None,
            'rates': {'input': input_rate, 'output': output_rate, 'cache_read': cache, 'cache_write': None},
            'rate_status': 'official_public_quote_not_account_settlement_confirmation',
        })
    config = {
        'schema_version': 1, 'status': 'DRAFT_BLOCKED_NOT_FROZEN', 'created_at_utc': checked,
        'provider': 'siliconflow', 'endpoint': runner.ENDPOINT, 'currency': 'CNY',
        'secret_file': '%LOCALAPPDATA%/HAIscope/secrets/providers.json',
        'global_ledger': str(ROOT / '50-实验/实验数据/费用账本/multimodel-global.json'),
        'pricing_checked_at': checked,
        'pricing_source': 'https://www.siliconflow.cn/pricing',
        'pricing_evidence': 'configuration/SiliconFlow-参数与计费核验.md',
        'pricing_confirmed': False, 'reasoning_billing_confirmed': False,
        'currency_confirmed': True, 'reserves_confirmed': False, 'models_confirmed': True,
        'models_confirmation': '用户已选择采用平台可用型号；Qwen3.8-27B不是Qwen3.8 Flash别名。',
        'fx': {'cny_per_usd': None, 'checked_at': None, 'source': None, 'confirmed': False},
        'limits': {'stage_cny': 50, 'stop_cny': 450},
        'limit_semantics': 'Stage also <= USD10 x reviewed FX; stop also <= USD90 x reviewed FX. No recharge or auto recharge changes.',
        'labels': {'SocialTC': labels, 'ToxiCN': ['有毒', '无毒']}, 'models': models,
        'blockers': [
            'max_tokens excludes thinking; no verified inclusive hard output/charge bound for the three exact deployments.',
            'Exact per-model thinking controls/default behavior still require confirmation.',
            'Public model metadata conflicts with pricing center; cache-write billing and inclusive usage settlement are not confirmed.',
            'Reviewed dated CNY/USD management conversion is not yet entered; no balance or server-side spending cap asserted.',
        ],
    }
    cases = load(run / 'cases.json')
    references = {row['id']: row for row in load(run / 'references-local-only.json')}
    assert len(cases) == 66 and len(references) == 66
    for task in runner.TASKS:
        assert Counter(c['sampling_type'] for c in cases if c['task'] == task) == {'sanity': 3, 'random': 10, 'boundary': 20}
    assert {c['id'] for c in cases} == set(references)
    for case in cases:
        source = physical_path(case['source'])
        ref = references[case['id']]
        assert sha(source) == ref['source_sha256']
        row = load(source)[case['source_index']]
        text_field = 'content' if case['task'] == 'ToxiCN' else 'query'
        assert case['text'] == row[text_field], 'Source content mismatch'
    requests = runner.build_requests(run, config)
    assert len(requests) == 378 and len({r['id'] for r in requests}) == 378
    assert Counter(r['phase'] for r in requests) == {'sanity': 18, 'first10': 120, 'remaining': 240}
    for request in requests:
        assert request['body']['messages'][1] == {'role': 'user', 'content': request['text']}
        assert set(request['body']) == {'temperature', 'max_tokens', 'response_format', 'model', 'messages'}
    grouped = {}
    for request in requests:
        grouped.setdefault((request['case_id'], request['round']), []).append(request['body']['messages'])
    assert all(len(items) == 3 and all(item == items[0] for item in items) for items in grouped.values())
    checks = {
        'checked_at_utc': checked, 'status': 'offline_draft_only_no_inference',
        'cases': 66, 'requests': 378, 'phase_counts': dict(Counter(r['phase'] for r in requests)),
        'checks': {'source_text_and_hashes': True, 'references_separate': True,
                   'same_material_across_models': True, 'unique_request_ids': True,
                   'per_task_3_sanity_10_random_20_boundary': True},
        'known_limitations': ['first10 follows frozen candidate order: ten boundary candidates per task; random strata are in remaining stage.',
                              'Draft hashes are provenance, not authorization or a successful runner preflight.'],
        'source_hashes': {p: sha(run / p) for p in ['cases.json', 'references-local-only.json', 'guides/ToxiCN.md', 'guides/SocialTC.md', 'sampling-manifest.json']},
        'blockers': config['blockers'], 'submitted': 0,
    }
    save_new(run / 'configuration/models-draft-v1.json', config)
    save_new(run / 'requests-draft-v1.json', requests)
    save_new(run / 'offline-validation-v1.json', checks)
    print(json.dumps({'status': checks['status'], 'cases': 66, 'requests': 378, 'submitted': 0}, ensure_ascii=True))


if __name__ == '__main__':
    main()
