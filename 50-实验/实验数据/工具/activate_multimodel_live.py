"""Activate user-requested serial live calls; preserve unresolved billing guarantees."""
import json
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


def main():
    target = RUN / 'configuration/frozen-models.json'
    if target.exists():
        raise SystemExit('Existing configuration preserved.')
    c = json.loads((RUN / 'configuration/models-draft-v1.json').read_text('utf-8'))
    now = datetime.now(timezone.utc).isoformat()
    c.update(status='LIVE_SERIAL_OPERATIONAL_RESERVE_NOT_HARD_GUARANTEE',
             execution_policy='user_requested_live_operational_reserve',
             live_call_authorization='真实调用啊，我们要看分歧吧，你能了解我们要做的吗',
             hard_cost_guarantee=False, public_quote_budgeting_confirmed=True,
             pricing_confirmed=False, reasoning_billing_confirmed=False,
             reserves_confirmed=True, pricing_checked_at=now,
             reserves_confirmation_scope='Conservative management reserve only, NOT verified provider maximum charge',
             activated_at_utc=now)
    c['fx'] = dict(cny_per_usd='6.686583', checked_at=now, source='https://open.er-api.com/v6/latest/USD',
                   source_time='Tue, 10 Nov 2026 00:02:31 +0000', confirmed=True)
    for m in c['models']:
        # Full published context plus visible answer is reserved even with thinking disabled.
        # No claim is made that this is a provider-enforced thinking/output ceiling.
        m['parameters']['enable_thinking'] = False
        m['reasoning_mode'] = 'explicit_enable_thinking_false_provider_behavior_checked_on_return'
        m['max_billable_tokens'] = m['published_context_tokens_not_billing_bound'] + m['parameters']['max_tokens']
        m['billing_bound_type'] = 'operational_full_context_reserve'
        m['billing_bounds_confirmed'] = False
        m['billing_bounds_source'] = 'https://www.siliconflow.cn/models ; full context + visible output management reserve, not a verified hard bound'
        m['per_call_reserve_cny'] = '1'
        # Use maximum conflicting public quote; never assume cache discount/free GLM.
        if m['alias'] == 'qwen':
            m['rates']['output'] = '14.4'
        m['rates']['cache_read'] = m['rates']['input']
        m['rates']['cache_write'] = m['rates']['input']
        m['rate_status'] = 'conservative_public_quote_estimate_not_platform_actual_charge'
    c['blockers'] = []
    c['unresolved_limitations'] = [
        'Provider hard total output/thinking cost ceiling not established; explicit latest user request proceeds with operational reserves.',
        'enable_thinking=false requested; exact per-deployment behavior must be checked from returned usage.',
        'Cost figures are conservative public-rate estimates, not platform settlement; cache discounts ignored.',
        'Sequential only; no retries; stop on any unknown, validation error, abnormal usage or operational reserve exceedance.',
    ]
    with target.open('x', encoding='utf-8') as f:
        json.dump(c, f, ensure_ascii=False, indent=2)
        f.write('\n')
    print('Created live serial configuration; unknown hard bounds remain explicitly false.')


if __name__ == '__main__':
    main()
