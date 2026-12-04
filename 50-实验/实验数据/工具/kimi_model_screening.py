"""Isolated Kimi continuation: 327 immutable prior entries, six sanity + sixty R1.
prepare/report are offline; only explicit run-* commands can read a key or POST.
run-probe addresses ONLY the first sanity job, never the next pending request.
"""
import argparse
import copy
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



def module(name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name('third_model_screening.py'))
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


# Two independent instances: do not alter the frozen Ling contract or its globals.
old = module('kimi_historical_third')
x = module('kimi_isolated_third')
r = x.r
SEGMENT = 'kimi-model-screen-v1'
QUOTE = '那就用kimi 不用新密钥，找一个能用的模型就可以'
BASELINE_COUNT = 327
EXPECTED_STATUSES = {'returned': 325, 'submitted': 1, 'unknown': 1}
x.SEGMENT = SEGMENT
x.QUOTE = QUOTE
x.BASELINE_COUNT = BASELINE_COUNT
x.EXPECTED_STATUSES = EXPECTED_STATUSES
_base_sources = x.original_sources
_base_manifest = x.make_manifest
_base_config = x.model_config
_base_parse = r.parse
RESPONSE_MODEL_IDS = ['Pro/moonshotai/Kimi-K2.6', 'moonshotai/Kimi-K2.6']


def parse(raw, request, c):
    allowed = request.get('allowed_response_model_ids')
    if (allowed == RESPONSE_MODEL_IDS and request['body']['model'] == RESPONSE_MODEL_IDS[0]
            and isinstance(raw, dict) and raw.get('model') in allowed):
        request = copy.deepcopy(request)
        request['body']['model'] = raw['model']
    return _base_parse(raw, request, c)


r.parse = parse


def historical(run, baseline):
    """Validate old Ling as-is, including its failed returned response, not as a retry."""
    run = active_path(run)
    historical_c, _, manifest, seal = old.load(run)
    r.require(baseline[:old.BASELINE_COUNT] == manifest['baseline_entries'], 'Historical Ling baseline changed.')
    old.validate(run, manifest, seal, {'entries': baseline}, diagnostic=True)
    tail = baseline[old.BASELINE_COUNT:]
    r.require(len(tail) == 1 and tail[0]['status'] == 'returned' and not old.a.new_ok(tail[0]),
              'Expected the single preserved failed Ling response.')
    e = tail[0]
    payloads = {kind: r.read(old.out(run) / kind / (e['request_id'] + '.json'))
                for kind in ('raw', 'usage', 'parsed')}
    for kind, value in payloads.items():
        r.require(r.digest(value) == e.get(kind + '_digest'), 'Historical Ling response digest changed.')
    value, issues = old.r.parse(payloads['raw'], manifest['jobs'][0]['request'], historical_c)
    r.require(old.r.clean(payloads['raw']) == payloads['raw']
              and payloads['raw'].get('usage') == payloads['usage']
              and payloads['parsed'] == {'value': value, 'issues': issues},
              'Historical Ling cleaned raw/usage/parsed binding changed.')
    # Bind ALL old sealed files, not merely the old request list.
    return {str((old.out(run) / name).relative_to(run)).replace('\\', '/'): r.sha(old.out(run) / name)
            for name in ('seal.json', 'manifest.json', 'model-config.json', 'requests.json')}


def original_sources(run, requests):
    run = active_path(run)
    sources = _base_sources(run, requests)
    previous = old.out(run)
    manifest = r.read(previous / 'manifest.json')
    for job in manifest['jobs']:
        r.require(job['request']['id'] not in sources, 'Historical segment request ID collision.')
        sources[job['request']['id']] = (job['request'], previous)
    return sources


def model_config(value, c):
    m = _base_config(value, c)
    r.require(value['family'].casefold() in {'kimi', 'moonshot-kimi'} and 'moonshotai/kimi-' in m['id'].casefold(),
              'Kimi-family model configuration required.')
    allowed = value.get('response_model_ids')
    r.require(allowed is None or (m['id'] == RESPONSE_MODEL_IDS[0] and allowed == RESPONSE_MODEL_IDS
                                and value.get('response_model_identity_source')
                                and value.get('response_model_identity_evidence') == {
                                    'modelName': RESPONSE_MODEL_IDS[0], 'targetModelName': RESPONSE_MODEL_IDS[1]}),
              'Only the preverified exact Kimi deployment/target response mapping is allowed.')
    return m


def make_manifest(run, c, requests, baseline, verified):
    run = active_path(run)
    pins = historical(run, baseline)
    previous = r.read(old.out(run) / 'model-config.json')
    r.require(verified['model']['alias'].casefold() != previous['model']['alias'].casefold()
              and verified['model']['id'] != previous['model']['id'], 'Kimi must not reuse the failed Ling identity.')
    result = _base_manifest(run, c, requests, baseline, verified)
    if verified.get('response_model_ids') is not None:
        for job in result['jobs']:
            job['request']['allowed_response_model_ids'] = copy.deepcopy(verified['response_model_ids'])
    result['prior_segment_seals'] = pins
    return result


x.original_sources = original_sources
x.model_config = model_config
x.make_manifest = make_manifest
prepare = x.prepare
load = x.load
validate = x.validate
execute = x.execute
report = x.report
reasoning_ok = x.reasoning_ok
out = x.out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, default=r.DEFAULT_RUN)
    sub = parser.add_subparsers(dest='command', required=True)
    prep = sub.add_parser('prepare')
    prep.add_argument('--model-config', type=Path, required=True)
    for command in ('run-probe', 'run-sanity', 'run-screen', 'report'):
        sub.add_parser(command)
    args = parser.parse_args()
    try:
        run = active_path(args.run)
        if args.command == 'prepare':
            result = prepare(run, args.model_config)
        elif args.command == 'report':
            result = report(run)
        else:
            result = execute(run, 'remaining' if args.command == 'run-screen' else 'sanity',
                             limit=1 if args.command == 'run-probe' else None)
        print(json.dumps(result, ensure_ascii=False, indent=2))
    except r.CheckFailure as exc:
        parser.exit(2, str(exc) + '\n')
    except old.r.CheckFailure as exc:
        parser.exit(2, str(exc) + '\n')
    except Exception:
        parser.exit(2, 'Stopped: invalid local material/I/O; inspect locally, never retry automatically.\n')


if __name__ == '__main__':
    main()
