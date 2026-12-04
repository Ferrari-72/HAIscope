"""Migrate an existing user-owned Novita key into a restricted local secret file."""
import json
import os
import subprocess
import tempfile
from pathlib import Path


def main():
    local = Path(os.environ['LOCALAPPDATA']) / 'HAIscope' / 'secrets'
    target = local / 'providers.json'
    source = Path('E:/HAI scope/data/ANT-A/novita.key')
    if target.exists():
        raise SystemExit('Existing secret file preserved; no changes made.')
    if not source.is_file():
        raise SystemExit('Existing Novita key file not found; no changes made.')
    key = source.read_text(encoding='utf-8-sig').strip()
    if not key or '\n' in key or '\r' in key:
        raise SystemExit('Existing key file invalid; no changes made.')
    user = subprocess.run(['whoami', '/user', '/fo', 'csv', '/nh'], capture_output=True, check=True).stdout.decode(errors='replace')
    import re
    matches = re.findall(r'S-1-5-21-[0-9-]+', user)
    if len(matches) != 1:
        raise SystemExit('Cannot determine current user SID.')
    sid = matches[0]
    local.mkdir(parents=True, exist_ok=True)
    # Restrict the directory before any credential bytes are written.
    for args in [
        ['icacls', str(local), '/inheritance:r'],
        ['icacls', str(local), '/grant:r', '*' + sid + ':(OI)(CI)F', '*S-1-5-18:(OI)(CI)F'],
    ]:
        result = subprocess.run(args, capture_output=True)
        if result.returncode:
            raise SystemExit('Secret directory ACL update failed; no credential written.')
    fd, temp = tempfile.mkstemp(prefix='.providers-', dir=local)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as f:
            json.dump({'format_version': '1.0', 'providers': {'novita': {'api_key': key}}}, f)
            f.flush()
            os.fsync(f.fileno())
        os.rename(temp, target)
    finally:
        if os.path.exists(temp):
            os.unlink(temp)
    # Output only ACL and path, never content or credential length.
    result = subprocess.run(['icacls', str(target)], capture_output=True)
    print(json.dumps({'created': str(target), 'provider': 'novita', 'key_value_logged': False, 'acl_check_exit_code': result.returncode}, ensure_ascii=True))
    print(json.dumps({'acl_output': result.stdout.decode('gbk', errors='replace')}, ensure_ascii=True))


if __name__ == '__main__':
    main()
