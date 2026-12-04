"""Read-only official-source acquisition; never imports or executes downloaded code.
Run with python -I from a trusted working directory. Each response has a fresh directory.
"""
import argparse
import datetime as dt
import hashlib
import json
from pathlib import Path
import tempfile
import urllib.error
import urllib.request

import importlib.util as _path_import
_path_spec = _path_import.spec_from_file_location('experiment_paths', Path(__file__).with_name('experiment_paths.py'))
_paths = _path_import.module_from_spec(_path_spec)
_path_spec.loader.exec_module(_paths)


BASE = Path('F:/HAIscope/30-数据/ToxiCN')
SOURCES = BASE / 'sources'
MANIFEST = BASE / 'source-manifest.json'


def acquire(url, name):
    if Path(name).name != name or name in {'.', '..'}:
        raise ValueError('Only a simple output filename is accepted')
    SOURCES.mkdir(parents=True, exist_ok=True)
    folder = Path(tempfile.mkdtemp(prefix='official_', dir=SOURCES))
    request = urllib.request.Request(url, headers={'User-Agent': 'HAIscope-source-verification/1.0', 'Accept': '*/*'})
    record = {'requested_url': url, 'retrieved_at_utc': dt.datetime.now(dt.timezone.utc).isoformat(), 'directory': str(folder)}
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            body = response.read()
            record.update({'final_url': response.geturl(), 'http_status': response.status,
                           'content_type': response.headers.get('Content-Type'),
                           'etag': response.headers.get('ETag'), 'last_modified': response.headers.get('Last-Modified')})
        target = folder / name
        target.write_bytes(body)
        record.update({'local_path': str(target), 'bytes': len(body), 'sha256': hashlib.sha256(body).hexdigest()})
    except Exception as exc:
        record.update({'error': str(exc), 'http_status': getattr(exc, 'code', None)})
    manifest = json.loads(MANIFEST.read_text(encoding='utf-8')) if MANIFEST.exists() else {
        'dataset': 'ToxiCN', 'official_repository': 'https://github.com/DUT-lujunyu/ToxiCN',
        'method': 'Public read-only HTTP. Every external response saved in its own new directory. No upstream code execution.',
        'downloads': []}
    manifest['downloads'].append(record)
    manifest['updated_at_utc'] = dt.datetime.now(dt.timezone.utc).isoformat()
    MANIFEST.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(record, ensure_ascii=True, indent=2))


def audit(manifest_path):
    import collections
    import csv

    manifest_path = _paths.active_path(manifest_path)
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    files = {Path(x['local_path']).name: x for x in manifest['downloads'] if 'local_path' in x}
    commit = json.loads(_paths.physical_path(files['commit.json']['local_path']).read_text(encoding='utf-8'))
    tree = json.loads(_paths.physical_path(files['tree.json']['local_path']).read_text(encoding='utf-8'))
    blobs = {x['path']: x for x in tree['tree'] if x['type'] == 'blob'}
    integrity = []
    for rec in manifest['downloads']:
        if 'local_path' not in rec:
            continue
        raw = _paths.physical_path(rec['local_path']).read_bytes()
        result = {'local_path': rec['local_path'], 'sha256_matches_manifest': hashlib.sha256(raw).hexdigest() == rec['sha256']}
        prefix = 'https://raw.githubusercontent.com/DUT-lujunyu/ToxiCN/' + commit['sha'] + '/'
        if rec['requested_url'].startswith(prefix):
            repo_path = rec['requested_url'][len(prefix):]
            git_sha = hashlib.sha1(b'blob ' + str(len(raw)).encode('ascii') + b'\0' + raw).hexdigest()
            result['git_blob_matches_pinned_tree'] = git_sha == blobs[repo_path]['sha'] and len(raw) == blobs[repo_path]['size']
        integrity.append(result)
    with _paths.physical_path(files['ToxiCN_1.0.csv']['local_path']).open(encoding='utf-8-sig', newline='') as handle:
        reader = csv.DictReader(handle)
        headers = reader.fieldnames
        csv_rows = list(reader)
    scalar_fields = ('toxic', 'toxic_type', 'expression', 'length', 'num_attacked')
    vector_fields = ('toxic_one_hot', 'toxic_type_one_hot', 'expression_one_hot', 'target')
    for row in csv_rows:
        for key in scalar_fields:
            row[key] = int(row[key])
        for key in vector_fields:
            row[key] = json.loads(row[key])
    train = json.loads(_paths.physical_path(files['train.json']['local_path']).read_text(encoding='utf-8'))
    test = json.loads(_paths.physical_path(files['test.json']['local_path']).read_text(encoding='utf-8'))

    def counts(values):
        return dict(sorted(collections.Counter(str(x) for x in values).items()))

    def summary(rows):
        expected_keys = set(rows[0])
        problems = collections.Counter()
        for r in rows:
            if set(r) != expected_keys:
                problems['inconsistent_keys'] += 1
            if not isinstance(r['content'], str) or not r['content'].strip():
                problems['missing_or_empty_content'] += 1
            if r['toxic'] not in (0, 1):
                problems['invalid_toxic'] += 1
            if r['toxic_type'] not in (0, 1, 2):
                problems['invalid_toxic_type'] += 1
            if r['expression'] not in (0, 1, 2, 3):
                problems['invalid_expression'] += 1
            if r['toxic'] != int(r['toxic_type'] != 0):
                problems['toxic_type_inconsistent_with_toxic'] += 1
            if (r['expression'] != 0) != (r['toxic_type'] == 2):
                problems['expression_inconsistent_with_hate'] += 1
            if r['toxic_one_hot'] != [int(i == r['toxic']) for i in range(2)]:
                problems['binary_one_hot_inconsistent'] += 1
            for k in vector_fields:
                if not isinstance(r[k], list) or any(type(v) is not int or v not in (0, 1) for v in r[k]):
                    problems['invalid_vector_' + k] += 1
            if not isinstance(r['length'], int) or r['length'] < 0:
                problems['invalid_length'] += 1
        text_counts = collections.Counter(r['content'] for r in rows)
        return {'rows': len(rows), 'fields': list(rows[0]),
                'field_python_types_after_csv_numeric_parsing': {k: sorted({type(r[k]).__name__ for r in rows}) for k in rows[0]},
                'label_counts': {k: counts(r[k] for r in rows) for k in ('toxic', 'toxic_type', 'expression')},
                'platform_counts': counts(r['platform'] for r in rows), 'topic_counts': counts(r['topic'] for r in rows),
                'vector_dimensions': {k: counts(len(r[k]) for r in rows) for k in vector_fields},
                'vector_value_frequencies': {k: counts(json.dumps(r[k]) for r in rows) for k in vector_fields[:3]},
                'missing_cells': {k: sum(r[k] is None or r[k] == '' for r in rows) for k in rows[0]},
                'duplicate_content_extra_rows': sum(n - 1 for n in text_counts.values()),
                'length_differs_from_python_len_content': sum(r['length'] != len(r['content']) for r in rows),
                'validation_issues': dict(problems)}

    # Compare scalar labels and content without interpreting or changing the task.
    common = ('platform', 'topic', 'content', 'toxic', 'toxic_type', 'expression', 'length')
    def fingerprint(r):
        return tuple(r[k] for k in common)
    def vectors_match(r):
        return (r['toxic_type_one_hot'] == [int(r['toxic_type'] == i) for i in (1, 2)] and
                r['expression_one_hot'] == [int(r['expression'] == i) for i in (1, 2, 3)])
    csv_by_key = {fingerprint(r): r for r in csv_rows}
    split_rows = train + test
    split_match = collections.Counter(fingerprint(r) for r in csv_rows) == collections.Counter(fingerprint(r) for r in split_rows)
    result = {'pinned_commit': commit['sha'], 'commit_date_utc': commit['commit']['committer']['date'],
              'tree_truncated': tree['truncated'], 'integrity': integrity,
              'datasets': {'ToxiCN_1.0.csv': summary(csv_rows), 'train.json': summary(train), 'test.json': summary(test)},
              'cross_checks': {
                  'csv_equals_train_plus_test_on_common_scalar_fields_multiset': split_match,
                  'train_test_shared_exact_content_count': len({r['content'] for r in train} & {r['content'] for r in test}),
                  'train_test_shared_common_field_fingerprint_count': len({fingerprint(r) for r in train} & {fingerprint(r) for r in test}),
                  'csv_full_one_hot_mismatch_rows': sum(any(r[k] != [int(i == r[label]) for i in range(n)] for k, label, n in [('toxic_one_hot', 'toxic', 2), ('toxic_type_one_hot', 'toxic_type', 3), ('expression_one_hot', 'expression', 4)]) for r in csv_rows),
                  'json_reduced_one_hot_mismatch_rows': sum(not vectors_match(r) for r in split_rows),
                  'json_target_not_csv_first_five_mismatch_rows': sum(fingerprint(r) not in csv_by_key or r['target'] != csv_by_key[fingerprint(r)]['target'][:5] for r in split_rows),
                  'csv_num_attacked_not_target_first_five_sum_rows': sum(r['num_attacked'] != sum(r['target'][:5]) for r in csv_rows),
                  'reporting_binary_labels': counts(r['toxic'] for r in csv_rows if r['expression'] == 3)
              }}
    manifest['verification'] = result
    manifest['updated_at_utc'] = dt.datetime.now(dt.timezone.utc).isoformat()
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(result, ensure_ascii=True, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('url', nargs='?')
    parser.add_argument('name', nargs='?')
    parser.add_argument('--audit-manifest')
    args = parser.parse_args()
    if args.audit_manifest:
        audit(args.audit_manifest)
    elif args.url and args.name:
        acquire(args.url, args.name)
    else:
        parser.error('Provide URL and filename, or --audit-manifest PATH')
