"""Store a SiliconFlow key through hidden terminal input; never contact a provider."""
import csv
import getpass
import io
import json
import os
import re
import subprocess
import tempfile
import warnings
from pathlib import Path


def restrict_directory(path):
    result = subprocess.run(
        ['whoami', '/user', '/fo', 'csv', '/nh'], capture_output=True, check=True
    )
    rows = list(csv.reader(io.StringIO(result.stdout.decode(errors='replace'))))
    sids = [field for row in rows for field in row
            if re.fullmatch(r'S-1-5-21-[0-9-]+', field)]
    if len(sids) != 1:
        raise ValueError('Cannot identify the current Windows user.')
    path.mkdir(parents=True, exist_ok=True)
    commands = [
        ['icacls', str(path), '/inheritance:r'],
        ['icacls', str(path), '/grant:r',
         '*' + sids[0] + ':(OI)(CI)F', '*S-1-5-18:(OI)(CI)F'],
    ]
    for command in commands:
        subprocess.run(command, capture_output=True, check=True)


def main():
    folder = Path(os.environ['LOCALAPPDATA']) / 'HAIscope' / 'secrets'
    target = folder / 'providers.json'
    temporary = None
    try:
        restrict_directory(folder)
        config = json.loads(target.read_text(encoding='utf-8-sig')) if target.exists() else {'format_version': '1.0', 'providers': {}}
        if not isinstance(config, dict) or not isinstance(config.get('providers', {}), dict):
            raise ValueError('Invalid existing provider configuration.')
        providers = config.setdefault('providers', {})
        if 'siliconflow' in providers:
            if input('SiliconFlow already configured. Replace it? Type YES: ').strip() != 'YES':
                print('Cancelled. Existing configuration preserved.')
                return 0
        print('Paste the SiliconFlow API key below, then press Enter.')
        print('Input is hidden: no characters or asterisks will appear.')
        # Refuse getpass fallback: a non-interactive terminal must not echo the key.
        with warnings.catch_warnings():
            warnings.simplefilter('error', getpass.GetPassWarning)
            key = getpass.getpass('SiliconFlow API key (hidden): ').strip()
        if not key or any(char.isspace() for char in key) or not key.isascii():
            print('No key saved: empty input or invalid whitespace/characters.')
            return 1
        existing = providers.get('siliconflow', {})
        if not isinstance(existing, dict):
            existing = {}
        providers['siliconflow'] = {**existing, 'api_key': key}
        fd, temporary = tempfile.mkstemp(prefix='.providers-', dir=folder)
        with os.fdopen(fd, 'w', encoding='utf-8') as stream:
            json.dump(config, stream, ensure_ascii=True, indent=2)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, target)
        temporary = None
        print('Saved SiliconFlow key locally. Existing providers preserved.')
        print('No API requests were sent. The key was not printed.')
        return 0
    except (KeyboardInterrupt, EOFError):
        print('\nCancelled. No key saved.')
        return 1
    except Exception:
        print('Not saved: secure input or local file operation failed. No key printed.')
        return 1
    finally:
        if temporary is not None and os.path.exists(temporary):
            os.unlink(temporary)


if __name__ == '__main__':
    raise SystemExit(main())
