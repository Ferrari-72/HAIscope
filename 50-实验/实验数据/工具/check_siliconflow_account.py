"""Read documented SiliconFlow model catalog and balance without inference."""
import argparse
import datetime
import json
import os
import urllib.error
import urllib.request
from pathlib import Path

import importlib.util as _path_import
_path_spec = _path_import.spec_from_file_location('experiment_paths', Path(__file__).with_name('experiment_paths.py'))
_paths = _path_import.module_from_spec(_path_spec)
_path_spec.loader.exec_module(_paths)



class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    args.output = _paths.active_path(args.output)
    if args.output.exists():
        raise SystemExit('Existing evidence preserved.')
    path = Path(os.environ['LOCALAPPDATA']) / 'HAIscope/secrets/providers.json'
    key = json.loads(path.read_text(encoding='utf-8'))['providers']['siliconflow']['api_key']
    evidence = {'checked_at_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(), 'provider': 'siliconflow', 'base_url': 'https://api.siliconflow.cn/v1', 'inference_calls': 0, 'results': {}}
    for endpoint in ['/models', '/user/info']:
        result = {'method': 'GET', 'source': evidence['base_url'] + endpoint}
        try:
            request = urllib.request.Request(result['source'], headers={'Authorization': 'Bearer ' + key, 'Accept': 'application/json'})
            with urllib.request.build_opener(NoRedirect()).open(request, timeout=60) as response:
                result['http_status'] = response.status
                obj = json.load(response)
            if endpoint == '/models':
                models = obj.get('data', [])
                result['model_count'] = len(models)
                result['models'] = [{k: m[k] for k in ('id', 'object', 'owned_by', 'context_length', 'pricing') if k in m} for m in models]
            else:
                data = obj.get('data', obj)
                result['account_status_and_balance'] = {k: data[k] for k in ('status', 'balance', 'chargeBalance', 'totalBalance') if k in data}
                result['currency'] = 'unverified; consult official documentation'
        except urllib.error.HTTPError as exc:
            result.update(http_status=exc.code, error_type='HTTPError', body_suppressed=True)
        except Exception as exc:
            reason = getattr(exc, 'reason', exc)
            result.update(error_type=type(exc).__name__, reason_type=type(reason).__name__, errno=getattr(reason, 'errno', None))
        evidence['results'][endpoint] = result
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(evidence, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    summary = {k: {field: value for field, value in result.items() if field != 'models'} for k, result in evidence['results'].items()}
    model_ids = [m['id'] for m in evidence['results']['/models'].get('models', [])]
    summary['relevant_model_ids'] = [m for m in model_ids if any(t in m.lower() for t in ('qwen', 'deepseek', 'glm'))]
    print(json.dumps(summary, ensure_ascii=True, indent=2))


if __name__ == '__main__':
    main()
