"""Read documented Novita balance; save monetary fields only, never credentials."""
import argparse
import datetime
import json
import os
import socket
import urllib.error
import urllib.request
from pathlib import Path

import importlib.util as _path_import
_path_spec = _path_import.spec_from_file_location('experiment_paths', Path(__file__).with_name('experiment_paths.py'))
_paths = _path_import.module_from_spec(_path_spec)
_path_spec.loader.exec_module(_paths)



def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--resolved-ip')
    args = parser.parse_args()
    args.output = _paths.active_path(args.output)
    if args.output.exists():
        raise SystemExit('Existing evidence preserved.')
    secret = Path(os.environ['LOCALAPPDATA']) / 'HAIscope/secrets/providers.json'
    key = json.loads(secret.read_text(encoding='utf-8'))['providers']['novita']['api_key']
    original = socket.getaddrinfo
    if args.resolved_ip:
        import ipaddress
        ip = str(ipaddress.ip_address(args.resolved_ip))
        socket.getaddrinfo = lambda host, port, *a, **kw: original(ip if host == 'api.novita.ai' else host, port, *a, **kw)
    url = 'https://api.novita.ai/openapi/v1/billing/balance/detail'
    result = {'checked_at_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(), 'source': url, 'method': 'GET', 'inference_calls': 0, 'billing_unit': '1/10000 USD', 'not_a_spending_limit': True}
    allowed = {'availableBalance', 'cashBalance', 'creditLimit', 'pendingCharges', 'outstandingInvoices'}
    def monetary_fields(obj):
        if isinstance(obj, dict):
            out = {k: v for k, v in obj.items() if k in allowed and isinstance(v, (str, int, float))}
            for key, value in obj.items():
                if isinstance(value, (dict, list)):
                    child = monetary_fields(value)
                    if child:
                        out[key] = child
            return out
        if isinstance(obj, list):
            return [v for x in obj if (v := monetary_fields(x))]
        return None
    try:
        req = urllib.request.Request(url, headers={'Authorization': 'Bearer ' + key, 'Accept': 'application/json'})
        with urllib.request.urlopen(req, timeout=60) as response:
            result['http_status'] = response.status
            obj = json.load(response)
        result['balance_fields'] = monetary_fields(obj)
    except urllib.error.HTTPError as exc:
        result.update(http_status=exc.code, error_type='HTTPError', error_body_saved=False)
    except Exception as exc:
        result.update(error_type=type(exc).__name__, reason_type=type(getattr(exc, 'reason', None)).__name__)
    finally:
        socket.getaddrinfo = original
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(result, ensure_ascii=True, indent=2))


if __name__ == '__main__':
    main()
