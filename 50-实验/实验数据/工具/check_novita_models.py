"""Read public Novita model metadata only; never send inference or credentials."""
import argparse
import datetime
import ipaddress
import json
import socket
import urllib.error
import urllib.request
from pathlib import Path

import importlib.util as _path_import
_path_spec = _path_import.spec_from_file_location('experiment_paths', Path(__file__).with_name('experiment_paths.py'))
_paths = _path_import.module_from_spec(_path_spec)
_path_spec.loader.exec_module(_paths)



def main():
    p = argparse.ArgumentParser()
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--resolved-ip')
    args = p.parse_args()
    args.output = _paths.active_path(args.output)
    if args.output.exists():
        raise SystemExit('Output exists; preserve previous evidence.')
    original = socket.getaddrinfo
    if args.resolved_ip:
        address = str(ipaddress.ip_address(args.resolved_ip))
        socket.getaddrinfo = lambda host, port, *a, **kw: original(address if host == 'api.novita.ai' else host, port, *a, **kw)
    url = 'https://api.novita.ai/openai/v1/models'
    targets = ['qwen/qwen3.8-flash', 'deepseek/deepseek-v4.1-flash-1017']
    evidence = {'checked_at_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(), 'source': url, 'operation': 'GET models; no credentials, no inference', 'resolved_ip': args.resolved_ip, 'tls_verification': True}
    try:
        req = urllib.request.Request(url, headers={'Accept': 'application/json'})
        with urllib.request.urlopen(req, timeout=60) as response:
            evidence['http_status'] = response.status
            catalog = json.load(response)
        models = catalog['data']
        evidence['catalog_count'] = len(models)
        evidence['exact_targets'] = {t: [m for m in models if m.get('id') == t] for t in targets}
        evidence['glm_53_flash_candidates'] = [m for m in models if 'glm' in str(m.get('id', '')).lower() and '5.3' in str(m.get('id', '')) and 'flash' in str(m.get('id', '')).lower()]
        evidence['related_model_ids'] = [m['id'] for m in models if any(s in str(m.get('id', '')).lower() for s in ['qwen3.8', 'v4.1', 'glm'])]
    except urllib.error.HTTPError as exc:
        evidence.update(error_type='HTTPError', http_status=exc.code)
    except Exception as exc:
        reason = getattr(exc, 'reason', exc)
        evidence.update(error_type=type(exc).__name__, reason_type=type(reason).__name__, errno=getattr(reason, 'errno', None))
    finally:
        socket.getaddrinfo = original
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(evidence, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(evidence, ensure_ascii=True, indent=2))


if __name__ == '__main__':
    main()
