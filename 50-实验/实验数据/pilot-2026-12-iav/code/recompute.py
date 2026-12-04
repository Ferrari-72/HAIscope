"""Independently recompute the Task 17 tables and reference-access checks."""

import argparse
from collections import Counter, defaultdict, deque
from datetime import datetime
from decimal import Decimal
from functools import cache, lru_cache
from hashlib import file_digest, sha256
import json
from itertools import product
from math import comb, exp, fsum, isclose, isfinite, log2
from pathlib import Path
from random import Random
import re
from statistics import mean, median
from tempfile import TemporaryDirectory


PILOT = Path(__file__).resolve().parents[1]
WORLDS = ('W1', 'W2', 'W3')
AGENTS = ('A', 'B')
METHODS = ('iav', 'iav_noinfo', 'text', 'disagree', 'flip', 'random')
EVENTS = ('regress', 'fix', 's2_changes')
GRID_K = (10, 20, 40, 80)
TABLES = ('table1.md', 'table2_oracle.md', 'table3_iav.md', 'table4_asking.md', 'table5_triage.md',
          'table6_accept.md', 'table7_e2e.md')
ASK_GROUPS = ('R', 'L')
W3_REDUCED_ROLES = {'R-narrow', 'R-medium', 'R-broad', 'baseline'}
ASK_METHODS = ('random', 'hard', 'eig')
ASK_ERRORS = (0, 0.1, 0.2)
ASK_STOPS = ('posterior', 'max_q', 'no_boundary')
TRIAGE_CELLS = ('base', 'AA', 'L', 'N', 'R')
TRIAGE_VOTES = ('execution', 'gap', 'mixed', 'unresolved', 'other', None)
CONFIG = 'exec_config_v1.1'
BASELINE_MODELS = {'A': 'deepseek-ai/DeepSeek-V4.1-Flash', 'B': 'zai-org/GLM-5.3-Flash'}
PROXY_MODEL = 'Qwen/Qwen2.5-7B-Instruct'
D9_PROXY_MODEL = 'Pro/Qwen/Qwen2.5-7B-Instruct'
XING_PROXY_MODEL = 'XingChenAGI/Xing4.1-Preview'
NONCRITICAL_ESTIMATE_DIFFS = []
D10_GGUF = 'Qwen3.5-4B-ollama-a9d0a3e1.gguf'
D10_MODEL = f'local-llama.cpp/{D10_GGUF}'
D10_PARAMETERS = {'max_tokens': 1, 'temperature': 0, 'logprobs': True, 'top_logprobs': 10,
                  'chat_template_kwargs': {'enable_thinking': False}}


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def read_lines(path):
    with path.open(encoding='utf-8') as source:
        for line in source:
            yield json.loads(line)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def keys(rows, field):
    values = {}
    for row in rows:
        key = row[field]
        require(key not in values, f'duplicate {field}: {key}')
        values[key] = row
    return values


def ratio(correct, total):
    return f'{correct}/{total} ({correct / total:.2%})' if total else '— (0/0)'


def number(value, percent=False):
    if value is None:
        return '—'
    return f'{value:.2%}' if percent else f'{value:.2f}'


def average_optional(values, statistic=mean):
    known = [value for value in values if value is not None]
    return statistic(known) if known else None


def guide_headings(path):
    headings = []
    for match in re.finditer(r'(?m)^[ \t]{0,3}(#{1,6})[ \t]+([^\r\n]*)', path.read_text(encoding='utf-8')):
        headings.append((len(match[1]), re.sub(r'[ \t]+#+[ \t]*$', '', match[2]).strip()))
    return headings


@cache
def guide_labels(path):
    labels = []
    in_category_section = False
    for depth, title in guide_headings(path):
        if depth == 1 and 'ToxiCN' in title:
            return ('有毒', '无毒')
        if depth <= 2:
            in_category_section = depth == 2 and re.sub(r'^[一二三四五六七八九十\d]+[、.．]\s*', '', title) == '类别定义'
        elif in_category_section and depth == 4:
            labels.append(title)
    require(bool(labels), f'{path}: missing label headings')
    return tuple(labels)


def raw_response(root, digest):
    require(isinstance(digest, str) and re.fullmatch(r'[0-9a-f]{64}', digest), f'invalid response hash: {digest}')
    return read_json(root / 'runs/cache' / digest[:2] / f'{digest}.json')


def raw_choice(root, digest):
    return (raw_response(root, digest).get('choices') or [{}])[0]


class SocialAnnotationProvenance:
    """Bind a SocialTC annotation to the active model and original request."""

    def __init__(self, root, items):
        marker = root / 'runs/ann/socialtc/model_profile.json'
        pair = read_json(marker)['models'] if marker.is_file() else BASELINE_MODELS
        require(isinstance(pair, dict) and pair.keys() == set(AGENTS)
                and all(isinstance(model, str) and model.strip() for model in pair.values())
                and len(set(pair.values())) == len(AGENTS), f'{marker}: invalid SocialTC model binding')
        self.models = {**pair, 'PROXY': PROXY_MODEL}
        self.items = items
        self.ledger = defaultdict(list)
        self.systems = {}
        ledger_path = root / 'runs/ledger.jsonl'
        if ledger_path.is_file():
            with ledger_path.open('rb') as source:
                for line in source:
                    if not line.endswith(b'\n'):
                        break
                    entry = json.loads(line)
                    self.ledger[entry['request_hash']].append(entry)

    def verify(self, row, raw, guide, labels, *, expected_model=None):
        from hai.prompts import SYSTEM_ANNOTATE, USER_ANNOTATE

        item, digest = row['item_id'], row['request_hash']
        model = expected_model or self.models[row['agent']]
        if guide not in self.systems:
            fields = {'{exec_config}\n': '', '{guide}': guide.read_bytes().decode('utf-8'),
                      '{labels}': '、'.join(labels)}
            self.systems[guide] = re.sub(r'{exec_config}\n|{guide}|{labels}', lambda match: fields[match[0]], SYSTEM_ANNOTATE)
        scope_prefix = ['annotate', 'socialtc', row['version_id'], item, row['rep'], row['cell']]
        override_proxy = row['agent'] == 'PROXY' and model in (D9_PROXY_MODEL, XING_PROXY_MODEL)
        request = {'model': model, 'system': self.systems[guide],
                   'user': USER_ANNOTATE.format(hint='', text=self.items[item]['text']),
                   'json_mode': True, 'logprobs': False, 'max_tokens': 300}
        hash_scopes = {}
        for attempt in (0, 1):
            scope = [*scope_prefix, attempt]
            if override_proxy:
                scope.append(model)
            request['cache_scope'] = json.dumps(scope, ensure_ascii=False, separators=(',', ':'))
            data = json.dumps(request, sort_keys=True, ensure_ascii=False, separators=(',', ':')).encode('utf-8')
            hash_scopes[sha256(data).hexdigest()] = scope
        require(digest in hash_scopes, f'{item}: request hash does not bind annotation to {model}')
        entries = self.ledger.get(digest, ())
        if override_proxy:
            require(bool(entries) and all('cache_scope' in entry for entry in entries),
                    f'{item}: PROXY override ledger scope is missing')
        response_model = raw.get('model')
        require(response_model in (None, model), f'{item}: response model {response_model!r} differs from {model}')
        for entry in entries:
            require(entry.get('model') == model, f'{item}: request ledger model differs from {model}')
            if 'cache_scope' in entry:
                require(json.loads(entry['cache_scope']) == hash_scopes[digest],
                        f'{item}: request ledger scope differs from annotation')
        if raw.get('http_status') == 451:
            body = raw.get('body')
            require(isinstance(body, dict) and str(body.get('code')) == '20021'
                    and not raw.get('choices') and bool(entries)
                    and all(entry.get('http_status') == 451 and entry.get('provider_code') == 20021
                            and entry.get('usage_reported') is False for entry in entries),
                    f'{item}: HTTP 451 does not match the content-rejection ledger')
        else:
            require(response_model == model or bool(entries), f'{item}: no response or ledger evidence for {model}')


def choice_text(choice):
    return ((choice.get('message') or {}).get('content') or '').strip()


def annotation_payload(choice, labels):
    content = choice_text(choice)
    fenced = re.fullmatch(r'```(?:json)?\s*(.*?)\s*```', content, re.IGNORECASE | re.DOTALL)
    try:
        value = json.loads(fenced[1] if fenced else content)
    except json.JSONDecodeError:
        return None, None, None
    if not isinstance(value, dict) or value.get('label') not in labels:
        return None, None, None
    return (value['label'], *(value.get(field) if isinstance(value.get(field), str) else None for field in ('rule', 'reason')))


def annotation_cell(root, dataset, version, agent, rep, cell, expected, guide, *, provenance=None, expected_model=None):
    path = annotation_path(root, dataset, version, agent, rep, cell)
    records = keys(read_lines(path), 'item_id')
    require(records.keys() == expected, f'{path}: expected {len(expected)} rows, found {len(records)}')
    if dataset == 'socialtc':
        require(provenance is not None, 'SocialTC model provenance is required')
        stamp = path.with_suffix('.guide.sha256')
        require(stamp.read_text(encoding='ascii').strip() == sha256(guide.read_bytes()).hexdigest(),
                f'{path}: recorded guide hash differs from the current guide')
    labels = guide_labels(guide)
    result = {}
    for item, row in records.items():
        require((row['version_id'], row['agent'], row['rep'], row['cell']) == (version, agent, rep, cell), f'{path}: wrong annotation identity for {item}')
        raw = raw_response(root, row['request_hash'])
        if dataset == 'socialtc':
            provenance.verify(row, raw, guide, labels, expected_model=expected_model)
        label, rule, reason = annotation_payload((raw.get('choices') or [{}])[0], labels)
        require((row['label'], row['rule'], row['reason']) == (label, rule, reason)
                and row['valid'] is (label is not None), f'{path}: raw annotation differs for {item}')
        result[item] = label
    return result


def w2_xing_route(root, manifest):
    path = root / 'runs/proxy_routes/W2.json'
    if not path.exists():
        return False
    revisions = [row['revision_id'] for row in manifest['W2']['revisions']]
    require(len(revisions) == len(set(revisions)) == 7 and 'G-2' not in revisions
            and all(re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]*', version) for version in revisions),
            'W2: invalid published versions for PROXY route')
    expected = {'world': 'W2', 'route': 'xing', 'model': XING_PROXY_MODEL, 'split': 'test',
                'versions': ['G-2', *revisions]}
    require(read_json(path) == expected, f'{path}: invalid W2 PROXY route or version order')
    return True


def annotation_path(root, dataset, version, agent, rep, cell):
    return root / 'runs/ann' / dataset / version / agent / f'rep{rep}-{cell}.jsonl'

def oracle_cell(root, world, version, agent, rep, oracle, test, guide, provenance, *, xing_w2=False):
    require(world in WORLDS and agent in (*AGENTS, 'PROXY'), f'{world}/{agent}: invalid SocialTC oracle cell')
    require(rep == 0 or (rep == 1 and world == 'W2' and agent in AGENTS),
            f'{world}/{version}/{agent}: unexpected oracle repeat')
    initial_proxy = agent == 'PROXY' and version == f'G-{world[1:]}'
    xing_proxy = xing_w2 and world == 'W2' and agent == 'PROXY'
    test_only = (rep == 1 or (agent == 'B' and world != 'W2')
                 or (agent == 'PROXY' and (world != 'W2' or not initial_proxy or xing_proxy)))
    expected_model = D9_PROXY_MODEL if agent == 'PROXY' and world != 'W2' else None
    if xing_proxy:
        expected_model = XING_PROXY_MODEL
    cell = 'oracle-xing' if xing_proxy else 'oracle'
    return annotation_cell(root, 'socialtc', version, agent, rep, cell, test if test_only else oracle,
                           guide, provenance=provenance, expected_model=expected_model)


def event(before, after, reference):
    if before is None or after is None:
        return 'invalid'
    if before == reference:
        return 'still_right' if after == reference else 'regress'
    return 'fix' if after == reference else 'still_wrong'


def table1(items, references, base):
    rows = []
    regions = {}
    dev = {item for item in items if items[item]['split'] == 'dev'}
    test = {item for item in items if items[item]['split'] == 'test'}
    for version in ('G', 'G-1', 'G-2', 'G-3'):
        failures = {}
        for agent in AGENTS:
            before, after, again = (base['G', agent, 0], base[version, agent, 0], base[version, agent, 1])
            old_correct = {item for item in items if before[item] == references[item]}
            correct = {item for item in items if after[item] == references[item]}
            failures[agent] = sorted(old_correct - correct)
            repairs = len(correct - old_correct)
            rows.append((agent, version, ratio(len(correct & test), len(test)), ratio(len(correct & dev), len(dev)),
                         f'{sum(v is None for v in after.values())} / {sum(v is None for v in again.values())}',
                         len(failures[agent]), repairs, ratio(sum(after[i] != again[i] for i in test), len(test))))
        if version != 'G':
            regions[f'region_{version[2:]}'] = failures
    return rows, regions


def table2_rows(world, revision, labels, pool, test, registered, before, after, repeat, references):
    covered = {agent: pool & after[agent].keys() for agent in AGENTS}
    shared = covered['A'] & covered['B']
    changes = {agent: {i for i in shared if before[agent][i] != after[agent][i]} for agent in AGENTS}
    both = {i for i in changes['A'] & changes['B'] if after['A'][i] is not None and after['A'][i] == after['B'][i]}
    stability = ratio(len(both), len(changes['A'] | changes['B']))
    rows = []
    for agent in AGENTS:
        agent_pool = covered[agent]
        outcomes = {i: event(before[agent][i], after[agent][i], references[i]) for i in agent_pool}
        counts = Counter(outcomes.values())
        local = agent_pool & set(registered[agent])
        elsewhere = agent_pool - local
        repeat_test = agent_pool & test
        repeat_rate = (ratio(sum(repeat[agent][i] != after[agent][i] for i in repeat_test), len(repeat_test))
                       if agent in repeat else '—')
        rows.append((world, revision, agent, ratio(sum(outcomes[i] == 'fix' for i in local), len(local)),
                     sum(after[agent][i] in labels and after[agent][i] != references[i] for i in elsewhere),
                     sum(outcomes[i] == 'regress' for i in elsewhere), stability, repeat_rate,
                     counts['fix'] - counts['regress'], counts['invalid']))
    return rows


def related_categories(edit, guide, rules):
    target = edit['target_title']
    labels = guide_labels(guide)
    relevant = {label for label in labels if label == target or label in edit['text'] or label in edit['applies_when']}
    relevant.update(rule['category'] for rule in rules if rule['source_title'] == target)
    stack = []
    for depth, title in guide_headings(guide):
        while stack and stack[-1][0] >= depth:
            stack.pop()
        if title == target:
            relevant.update(name for _, name in stack if name in labels)
        stack.append((depth, title))
    expanded = set(relevant)
    for rule in rules:
        adjacent = set(rule['priority_over']) | set(rule['competes_with'])
        if rule['category'] in relevant:
            expanded.update(adjacent)
        if adjacent & relevant:
            expanded.add(rule['category'])
    return expanded


def d10_probability(raw):
    """Recompute probability from one well-formed llama.cpp token envelope."""
    try:
        token, = raw['choices'][0]['logprobs']['content']
        top = token['top_logprobs']
        if not isinstance(top, list) or not top or len(top) > 10:
            return None
        scores = {}
        for candidate in (token, *top):
            spelling, value = candidate['token'], candidate['logprob']
            if not isinstance(spelling, str) or type(value) not in (int, float) or not isfinite(value) or value > 0:
                return None
            if spelling.strip() in {'是', '否'}:
                scores[spelling] = value
    except (IndexError, KeyError, TypeError, ValueError):
        return None
    if not scores:
        return 0.5, 'both_tokens_absent'
    pivot = max(scores.values())
    yes = sum(exp(value - pivot) for spelling, value in scores.items() if spelling.strip() == '是')
    total = sum(exp(value - pivot) for value in scores.values())
    return yes / total, None


def load_scope(root, candidates, row, items, test, initial_guide, ledger, fallback_counts):
    from hai.prompts import SCOPE_PROMPT

    revision = row['revision_id']
    source = row.get('candidate_id', revision)
    require(re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]*', source), f'{revision}: invalid scope candidate ID')
    identity = candidates.get('scope_identity', {})
    hashes = identity.get('binary_sha256', {})
    runtime = identity.get('runtime')
    require(identity.get('method') == 'D10' and identity.get('model') == D10_MODEL
            and identity.get('endpoint') == 'http://127.0.0.1:18399/v1/chat/completions'
            and identity.get('parameters') == D10_PARAMETERS
            and identity.get('prompt_sha256') == sha256(SCOPE_PROMPT.encode('utf-8')).hexdigest()
            and runtime in {'cpu', 'vulkan'}
            and identity.get('gpu_layers') == (99 if runtime == 'vulkan' else 0)
            and identity.get('threads') == 8 and identity.get('cache_reuse') == 256
            and identity.get('parallel') in (2, 4) and type(identity.get('context')) is int
            and identity['context'] > 0
            and 'llama-server.exe' in hashes
            and all(isinstance(h, str) and re.fullmatch(r'[0-9a-f]{64}', h)
                    for h in [identity.get('gguf_sha256'), *hashes.values()]),
            f'{revision}: missing or incompatible D10 scope identity')
    records = keys(candidates['scope'][source], 'item_id')
    require(test == records.keys(), f'{revision}: D10 scope evidence must cover exactly the test IDs')
    path = root / 'results/scope' / f'{source}.jsonl'
    require(sha256(path.read_bytes()).hexdigest() == candidates['scope_sha256'][source],
            f'{revision}: scope result differs from the D10 publication hash')
    published = keys(read_lines(path), 'item_id')
    require(test == published.keys(), f'{revision}: published D10 scope must cover exactly the test IDs')
    guide_text = initial_guide.read_bytes().decode('utf-8')
    scores = {}
    for item, record in records.items():
        edit = row['edit']
        prompt = SCOPE_PROMPT.format(applies_when=edit['applies_when'], excludes=edit['excludes'], text=items[item]['text'])
        attempts = record['request_hashes']
        require(len(attempts) in (1, 2), f'{revision}/{item}: unexpected scope attempts')
        value = None
        for attempt, digest in enumerate(attempts):
            require(value is None, f'{revision}/{item}: valid D10 scope was retried')
            cache_scope = f'task11:d10:scope:{edit["edit_id"]}:{item}:{attempt}'
            request = {'identity': identity, 'cache_scope': cache_scope,
                       'payload': {'model': D10_GGUF, **D10_PARAMETERS,
                                   'messages': [{'role': 'system', 'content': guide_text},
                                                {'role': 'user', 'content': prompt}]}}
            canonical = json.dumps(request, ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode('utf-8')
            require(sha256(canonical).hexdigest() == digest, f'{revision}/{item}: D10 request hash differs')
            request_path = root / 'runs/cache' / digest[:2] / f'{digest}.request'
            require(request_path.read_bytes() == canonical, f'{revision}/{item}: D10 cached request differs')
            entries = ledger.get(digest, ())
            require(bool(entries) and all(e.get('model') == D10_MODEL and e.get('cache_scope') == cache_scope
                                          and e.get('cost_cny') == 0 for e in entries),
                    f'{revision}/{item}: D10 zero-cost request ledger is missing or differs')
            value = d10_probability(raw_response(root, digest))
        require(value is not None and record['method'] == 'd10_logprobs' and record['valid'] is True,
                f'{revision}/{item}: invalid D10 logprobs after retry; no confirmed two-token absence')
        score, reason = value
        require(score == published[item]['p'], f'{revision}/{item}: D10 score differs from the raw probabilities')
        if reason is not None:
            fallback_counts[revision, reason] += 1
        scores[item] = score
    return scores


def jaccard(left, right):
    left_grams = {left[start:start + 3] for start in range(len(left) - 2)}
    right_grams = {right[start:start + 3] for start in range(len(right) - 2)}
    union = left_grams | right_grams
    return len(left_grams & right_grams) / len(union) if union else 0.0


def iav_inputs(test, items, before, after, proxy_before, proxy_after, scope, related, edit_text, references,
               *, evidence=None):
    require(test <= proxy_before.keys() and test <= proxy_after.keys() and test == scope.keys()
            and all(test <= before[agent].keys() and test <= after[agent].keys() for agent in AGENTS),
            'IAV inputs must cover the shared test pool')
    tied = sorted(test)
    Random(20261202).shuffle(tied)
    similarity = {i: jaccard(items[i]['text'], edit_text) for i in test}
    flip = {i: proxy_before[i] != proxy_after[i] for i in test}
    strata = {i: 'S1' if scope[i] >= 0.5 or flip[i] else 'S2' for i in test}
    for agent in AGENTS:
        scores = {}
        for i in test:
            disagree = before['A'][i] != before['B'][i]
            hit = before[agent][i] in related
            proxy_disagree = before[agent][i] != proxy_before[i]
            scores[i] = (scope[i] + flip[i] + hit + 0.5 * similarity[i],
                         disagree + proxy_disagree, similarity[i], disagree, flip[i])
            if evidence is not None:
                evidence[agent, i] = ({'scope': scope[i], 'proxy_flip': int(flip[i]), 'cat_hit': int(hit),
                                       'sim': similarity[i], 'old_disagree': int(disagree),
                                       'proxy_disagree': int(proxy_disagree)}, scores[i][0])
        ranks = {method: sorted(tied, key=lambda item: scores[item][column], reverse=True)
                 for column, method in enumerate(METHODS[:-1])}
        outcomes = {i: event(before[agent][i], after[agent][i], references[i]) for i in test}
        changes = {i for i in test if strata[i] == 'S2' and outcomes[i] != 'invalid' and before[agent][i] != after[agent][i]}
        yield agent, (ranks, strata, outcomes, changes)


def draw_sample(ranked, strata, k, seed):
    prefix = ranked[:k // 2]
    rest = sorted(strata.keys() - set(prefix))
    pools = {h: [i for i in rest if strata[i] == h] for h in sorted(set(strata[i] for i in rest))}
    budget = k - len(prefix)
    require(budget >= len(pools), f'k={k}: audit budget smaller than number of strata')
    quotas = {h: budget * len(pool) for h, pool in pools.items()}
    allocation = {h: max(1, quota // len(rest)) for h, quota in quotas.items()}
    while sum(allocation.values()) != budget:
        step = 1 if sum(allocation.values()) < budget else -1
        eligible = [h for h, amount in allocation.items() if 1 <= amount + step <= len(pools[h])]
        h = max(eligible, key=lambda group: step * (quotas[group] - allocation[group] * len(rest)))
        allocation[h] += step
    rng = Random(seed)
    return prefix, {h: rng.sample(pool, allocation[h]) for h, pool in pools.items()}


@lru_cache(maxsize=16384)
def exact_bounds(population, drawn, hits, alpha_denominator):
    """Invert both hypergeometric tails using integer probabilities."""
    denominator = comb(population, drawn)

    def accepted(events, start, stop):
        low = max(start, drawn - (population - events))
        high = min(stop, events, drawn)
        tail = sum(comb(events, x) * comb(population - events, drawn - x) for x in range(low, high + 1))
        return tail * alpha_denominator >= denominator

    smallest = hits
    largest = population - drawn + hits
    low, high = smallest, largest
    while low < high:
        mid = (low + high) // 2
        if accepted(mid, hits, drawn):
            high = mid
        else:
            low = mid + 1
    lower = low
    low, high = smallest, largest
    while low < high:
        mid = (low + high + 1) // 2
        if accepted(mid, 0, hits):
            low = mid
        else:
            high = mid - 1
    return lower, low


def estimates(prefix, audit, strata, outcomes, changes):
    result = {}
    sizes = Counter(strata.values())
    sizes.subtract(strata[i] for i in prefix)
    positives = {'regress': {i for i, e in outcomes.items() if e == 'regress'},
                 'fix': {i for i, e in outcomes.items() if e == 'fix'}, 's2_changes': changes}
    for metric, hit in positives.items():
        groups = [h for h in audit if metric != 's2_changes' or h == 'S2']
        lower = upper = len(hit.intersection(prefix))
        point = float(lower)
        for h in groups:
            hits = len(hit.intersection(audit[h]))
            n = len(audit[h])
            lo, hi = exact_bounds(sizes[h], n, hits, 20 * len(groups))
            point += sizes[h] * hits / n
            lower += lo
            upper += hi
        result[metric] = point, lower, upper
    return result


def detection(sample, outcomes, regressions):
    sampled = [outcomes[i] for i in sample]
    hits = sampled.count('regress')
    return (hits, sampled.count('fix'), int(bool(hits)) if regressions else None,
            sampled.index('regress') + 1 if hits else None, sampled.count('invalid'))


def average_detection(rows):
    return tuple(average_optional(values, median if index == 3 else mean)
                 for index, values in enumerate(zip(*rows, strict=True)))


def check_iav_world(path, world, cases, detection_rows, estimation_rows, *, stage=False):
    expected = {(revision, agent, k, method, seed) for revision, agent in cases for k in GRID_K
                for method in (*METHODS, 'estimation')
                for seed in (range(200) if method in ('random', 'estimation') else (None,))}
    by_case = defaultdict(list)
    draws = {}
    log_order = []
    bounds = {}
    truth_seen = set()
    full = {pair: Counter(data[2].values()) | Counter({'s2_changes': len(data[3])}) for pair, data in cases.items()}
    for row in read_lines(path):
        kind = row['type']
        if kind in ('start', 'end'):
            require(kind not in bounds, f'{path}: duplicate {kind} time')
            bounds[kind] = datetime.fromisoformat(row[f'{"started" if kind == "start" else "finished"}_utc'])
            continue
        pair = row['revision_id'], row['agent']
        require(row['world'] == world and pair in cases, f'{path}: invalid case {pair}')
        if kind == 'truth':
            if stage:
                require(pair not in truth_seen and Counter(row['counts']) == full[pair],
                        f'{path}: full-pool outcomes differ for {pair}')
                truth_seen.add(pair)
            continue
        k, seed = row['k'], row['seed']
        method = row['method'] if kind == 'detection' else kind
        key = (*pair, k, method, seed)
        require(key in expected, f'{path}: unexpected or repeated trial {key}')
        expected.remove(key)
        ranks, strata, outcomes, changed = cases[pair]
        if kind == 'detection':
            if method == 'random':
                sample = Random(seed).sample(sorted(strata), k)
                caller = '_random_outcomes'
            else:
                sample = ranks[method][:k]
                caller = '_ranked_outcomes'
            require(sample == row['selected'], f'{path}: independently generated ranked draw differs for {key}')
            if stage or k in (20, 40):
                detected = detection(sample, outcomes, full[pair]['regress'])
                if stage:
                    require(row['metrics'] == dict(zip(('regress', 'fix', 'found', 'first', 'invalid'), detected)),
                            f'{path}: detection metrics differ for {key}')
                if k in (20, 40):
                    by_case[(*pair, method, k)].append(detected)
        else:
            prefix, audit = draw_sample(ranks['iav'], strata, k, seed)
            require(prefix == row['prefix'] and audit == row['audit'], f'{path}: independently generated audit differs for {key}')
            sample = [*prefix, *(item for h in audit for item in audit[h])]
            caller = '_audit_outcomes'
            if stage or k in (20, 40):
                calculated = estimates(prefix, audit, strata, outcomes, changed)
                if stage:
                    check_draw_estimates(row, calculated, key, noncritical=k in (10, 80))
                for metric, (point, lower, upper) in calculated.items():
                    truth = full[pair][metric]
                    if k in (20, 40):
                        estimation_rows[k, metric].append((abs(point - truth), upper >= truth, upper - lower))
                if k == 40 and seed == 0:
                    draws[pair] = (sample, calculated)
        if not stage:
            log_order.extend((caller, item) for item in sample)
    require(not expected, f'{path}: missing {len(expected)} trials')
    if stage:
        require(truth_seen == cases.keys(), f'{path}: missing full-pool outcome rows')
    require(bounds.keys() == {'start', 'end'} and bounds['start'] < bounds['end'], f'{path}: missing or invalid run interval')
    for (_, _, method, k), rows in by_case.items():
        detection_rows[method, k].append(average_detection(rows))
    return draws, (bounds['start'], bounds['end'], log_order)


def check_draw_estimates(row, calculated, key, *, noncritical=False):
    stored = row['estimates']
    for metric, (point, lower, upper) in calculated.items():
        actual = stored.get(metric)
        matching = (actual is not None and actual['lower'] == lower and actual['upper'] == upper
                    and isclose(actual['point'], point, rel_tol=0.0, abs_tol=1e-12))
        if noncritical and not matching:
            NONCRITICAL_ESTIMATE_DIFFS.append((key, metric, actual, (point, lower, upper)))
        else:
            require(matching,
                    f'{key}: {metric} stored={actual}, independently computed={(point, lower, upper)}')
    require(stored.keys() == calculated.keys(), f'{key}: estimate metrics differ')


def table3_rows(detections, estimations):
    summary = {key: average_detection(values) for key, values in detections.items()}

    def detection_cells(values):
        return tuple(number(value, index == 2) for index, value in enumerate(values))

    rows = [(method, k, *detection_cells(summary[method, k])) for method in METHODS for k in (20, 40)]
    for k in (20, 40):
        for metric in EVENTS:
            error, coverage, width = map(mean, zip(*estimations[k, metric], strict=True))
            rows.append((k, metric, number(error), number(coverage, True), number(width)))
    for k in (20, 40):
        differences = (left - right if left is not None and right is not None else None
                       for left, right in zip(summary['iav', k], summary['iav_noinfo', k], strict=True))
        rows.append((k, *detection_cells(differences)))
    return rows


def acceptance(cases, draws):
    failures = []
    good = True
    for agent in AGENTS:
        _, strata, outcomes, changes = cases[agent]
        _, estimates_by_metric = draws[agent]
        fix, regress, change = (estimates_by_metric[name] for name in ('fix', 'regress', 's2_changes'))
        n = len(outcomes)
        s2 = sum(h == 'S2' for h in strata.values())
        criteria = ((fix[0] > regress[0], 'fix_hat - reg_hat > 0'), (fix[1] >= 1, 'fix_lower >= 1'),
                    (regress[2] * 20 <= n, 'reg_upper / N <= 0.05'),
                    (change[2] * 10 <= s2, 's2_change_upper / N_S2 <= 0.10'))
        failures.extend(f'{agent}: {description}' for passes, description in criteria if not passes)
        truth = Counter(outcomes.values())
        good &= truth['fix'] > truth['regress'] and truth['regress'] * 20 <= n and len(changes) * 10 <= s2
    return not failures, good, failures


def table6_row(world, revision, decision):
    accepted, good, failures = decision
    return (world, revision, '接受' if accepted else '待审', '真好' if good else '不好', '<br>'.join(failures) or '—')


def table_cells(path):
    actual = []
    for line in path.read_text(encoding='utf-8').splitlines():
        if not line.startswith('|'):
            continue
        cells = tuple(part.strip() for part in line.strip('|').split('|'))
        if all(re.fullmatch(r':?-+:?', part) for part in cells):
            continue
        if path.name == 'table3_iav.md':
            index = 1 if cells[0] in METHODS else 0
            if cells[index] not in {'20', '40'}:
                continue
        elif cells[0] in {'Agent', '世界', '决定', '方法', '组', '真值'}:
            continue
        actual.append(cells)
    return actual


def compare_cells(path, expected):
    differences = []
    actual = table_cells(path)
    if len(expected) != len(actual):
        differences.append(f'{path.name}: expected {len(expected)} rows, got {len(actual)}')
    for row, (want, got) in enumerate(zip(expected, actual), 1):
        if len(want) != len(got):
            differences.append(f'{path.name} row {row}: expected {len(want)} columns, got {len(got)}')
        for column, (value, displayed) in enumerate(zip(want, got), 1):
            if str(value) != displayed:
                differences.append(f'{path.name} row {row} col {column}: expected {value!s}, got {displayed}')
    return differences


def reference_log(root):
    return list(read_lines(root / 'runs/ref_access.jsonl'))


def audit_reference_log(log, iav_runs, asking, feedback, items, t_samples, task15):
    problems = []
    known_questions = set(asking) | feedback
    iav_callers = {'_audit_outcomes', '_ranked_outcomes', '_random_outcomes'}
    experiment_callers = iav_callers | {'_run_case', 'run_world', 'run_label_sessions', 'evaluate_oracle'}
    for row in log:
        caller = row['caller']
        purpose = row['purpose']
        item = row['item_id']
        task_caller = (caller.startswith(('run_asking.', 'run_iav.', 'hai.simuser.'))
                       or caller.rsplit('.', 1)[-1] in experiment_callers)
        if purpose == 'oracle_eval' and task_caller:
            problems.append(f'{caller} called oracle_eval for {item}')
        if purpose == 'sim_user' and item in items and items[item]['split'] == 'dev' and item not in known_questions:
            problems.append(f'sim_user dev item not in feedback or question history: {item}')

    intervals = sorted(iav_runs)
    social_iav_rows = []
    observed_t = []
    observed_15 = Counter()
    for row in log:
        time = datetime.fromisoformat(row['time'])
        item = row['item_id']
        caller = row['caller'].rsplit('.', 1)[-1]
        if row['purpose'] != 'iav_verify':
            continue
        if caller == 'verify_case' and item.startswith('socialtc-'):
            observed_15[item] += 1
        elif caller in iav_callers and item.startswith('socialtc-'):
            social_iav_rows.append((time, caller, item))
        elif caller == '_audit_outcomes' and item.startswith('toxicn-'):
            observed_t.append(item)
        else:
            problems.append(f'unattributed iav_verify: {row["caller"]} {item}')
    if observed_15 != task15:
        problems.append(f'Task 15 W access log differs from selected trials: {sum((observed_15 - task15).values())} extra, {sum((task15 - observed_15).values())} missing')
    if observed_t != t_samples:
        problems.append(f'Task 15 T access order differs from selected trials: expected {len(t_samples)}, got {len(observed_t)}')
    if any(first[1] >= second[0] for first, second in zip(intervals, intervals[1:])):
        problems.append('Task 14 world intervals overlap; reference rows lack world, revision, agent, k and seed for an exact attribution')
    else:
        assigned = 0
        for start, end, expected in intervals:
            actual = [(caller, item) for time, caller, item in social_iav_rows if start <= time <= end]
            assigned += len(actual)
            if actual != expected:
                mismatch = next((i for i, (left, right) in enumerate(zip(actual, expected), 1) if left != right), 'end')
                problems.append(f'Task 14 {start.isoformat()}: access order differs at {mismatch}; expected {len(expected)}, got {len(actual)}')
        if assigned != len(social_iav_rows):
            problems.append(f'Task 14: {len(social_iav_rows) - assigned} socialtc iav_verify rows outside recorded intervals')
    return problems


def ask_inputs(root, world, feedback, items, revision_roles):
    path = root / 'runs/asking' / world
    record = read_json(path / 'trials.json')
    trials = record['trials']
    groups = tuple(group for group in ASK_GROUPS if any(role.startswith(group + '-') for role in revision_roles.values()))
    expected = set(product(groups, ASK_METHODS, ASK_ERRORS, range(100)))
    all_asked = []
    seed0 = None
    excluded = set(feedback['feedback_ids'])
    for row in trials:
        key = row['group'], row['method'], row['eps_true'], row['seed']
        require(row['world'] == world and key in expected, f'{path}: invalid or repeated asking trial {key}')
        expected.remove(key)
        ids = [answer['item_id'] for answer in row['answers']]
        require(ids == row['asked'] and len(ids) == len(set(ids)) == row['n_q']
                and all(items[i]['split'] == 'dev' and i not in excluded for i in ids), f'{path}: inconsistent question trace {key}')
        all_asked.extend(ids)
        if key == ('R', 'eig', 0.1, 0):
            seed0 = row
    require(not expected, f'{path}: {len(expected)} missing asking trials')
    handoff = read_json(path / 'r_eig_eps01_seed0.json')
    require(seed0 is not None and all(handoff[key] == value for key, value in seed0.items())
            and set(handoff['feedback_ids']) == excluded and handoff['n_fill'] == feedback['n_fill'],
            f'{path}: asking handoff differs from the original world trial or feedback register')
    posterior = seed0['posterior']
    require(isinstance(posterior, dict) and bool(posterior), f'{path}: missing posterior for selected trial')
    chosen = max(posterior, key=posterior.__getitem__)
    require(chosen == seed0['chosen'], f'{path}: selected candidate differs from question trace posterior')
    unique_winner = sum(value == posterior[chosen] for value in posterior.values()) == 1
    return all_asked, chosen if unique_winner else 'none', len(seed0['asked']), record


def replay_questions(predictions, boundary, labels, references, method, noise, seed):
    candidates = sorted(predictions)
    posterior = (0.25,) * 4
    remaining = list(boundary)
    rng = Random(seed)
    assumed_noise = 0 if method == 'hard' else 0.1
    labels_n = len(labels)
    none_index = candidates.index('none')
    signatures = {item: tuple(predictions[c][item] for c in candidates) for item in boundary}

    def updated(signature, answer):
        weights = tuple(mass * (1 / labels_n if index == none_index else
                                1 - assumed_noise if label == answer else assumed_noise / (labels_n - 1))
                        for index, (mass, label) in enumerate(zip(posterior, signature)))
        evidence = fsum(weights)
        return evidence, tuple(weight / evidence for weight in weights) if evidence else weights

    def uncertainty(distribution):
        return -fsum(mass * log2(mass) for mass in distribution if mass > 0)

    def info(signature):
        active = {label for label, mass in zip(signature, posterior) if label is not None and mass > 0}
        if not active:
            return 0.0
        terms = []
        for label in active | {None}:
            if label is None and len(active) == labels_n:
                continue
            probability, after = updated(signature, label)
            multiplicity = labels_n - len(active) if label is None else 1
            terms.append(multiplicity * probability * uncertainty(after))
        return max(0.0, uncertainty(posterior) - fsum(terms))

    def largest_branch(signature):
        return max(Counter(label for label, mass in zip(signature, posterior)
                           if label is not None and mass > 0).values(), default=0)

    answers = []
    while max(posterior) < 0.9 and len(answers) < 10 and remaining:
        if method == 'random':
            item = rng.choice(remaining)
        else:
            scorer = largest_branch if method == 'hard' else info
            ranking = {signature: scorer(signature) for signature in {signatures[i] for i in remaining}}
            choose = min if method == 'hard' else max
            item = choose(remaining, key=lambda i: ranking[signatures[i]])
        reference = answer = references[item]
        if rng.random() < noise:
            answer = rng.choice([label for label in labels if label != reference])
        answers.append((item, answer, reference != answer))
        _, posterior = updated(signatures[item], answer)
        remaining.remove(item)
    stop = 'posterior' if max(posterior) >= 0.9 else 'max_q' if len(answers) == 10 else 'no_boundary'
    distribution = dict(zip(candidates, posterior, strict=True))
    return answers, distribution, stop


def deletion_windows(leakage_text, exact_text):
    positions = [match.start() for match in re.finditer(f'(?={re.escape(exact_text)})', leakage_text)]
    require(bool(exact_text) and bool(positions), 'deletion text is missing from the leakage register')
    windows = {leakage_text[start:start + 8] for start in range(len(leakage_text) - 7)}
    deleted = {leakage_text[start:start + 8] for start in range(len(leakage_text) - 7)
               if any(start < pos + len(exact_text) and pos < start + 8 for pos in positions)}
    return windows, deleted


def deletion_leak(text, exact_text, windows, deleted, guide_span=(0, 0), retained_offsets=()):
    if exact_text in text:
        return True
    start_guide, end_guide = guide_span
    for position in range(len(text) - 7):
        window = text[position:position + 8]
        if start_guide <= position <= end_guide - 8 and position - start_guide in retained_offsets:
            continue
        if window in windows and (window in deleted or position < start_guide or position + 8 > end_guide):
            return True
    return False


def response_strings(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        yield from value
        for child in value.values():
            yield from response_strings(child)
    elif isinstance(value, list):
        for child in value:
            yield from response_strings(child)


def asking_reason_prompt(template, fields, exact_text, windows, deleted, retained_offsets=()):
    prefix, suffix = template.split('{guide}', 1)

    def render(fragment):
        return re.sub(r'{(text|label)}', lambda match: fields[match[1]], fragment)

    before = render(prefix)
    prompt = before + fields['guide'] + render(suffix)
    span = len(before), len(before) + len(fields['guide'])
    return prompt, deletion_leak(prompt, exact_text, windows, deleted, span, retained_offsets)


def asking_reasons(root, world, trials, items, guide):
    from hai.prompts import SIM_USER_REASON_PROMPT

    path = root / 'runs/asking' / world / 'reason_cache.json'
    cache = read_json(path)
    require(cache['input_sha256'] == trials['input_sha256'], f'{world}: stale reason cache')
    deleted_row = next(row for row in read_json(root / 'guides/deletions.json') if row['world'] == world)
    exact_text = deleted_row['exact_text']
    windows, deleted = deletion_windows(deleted_row.get('leakage_text', exact_text), exact_text)
    guide_text = guide.read_bytes().decode('utf-8')
    original = (root / 'guides/G.md').read_bytes().decode('utf-8')
    require(original.count(exact_text) == 1 and original.replace(exact_text, '', 1) == guide_text,
            f'{world}: reason guide is not the verified exact deletion')
    retained_offsets = set()
    if world == 'W1':
        cut = original.index(exact_text)
        retained_offsets = {
            i for i in range(len(guide_text) - 7)
            if guide_text[i:i + 8] in deleted and not i < cut < i + 8
        }
    answers = {}
    for row in cache['responses']:
        key = row['item_id'], row['label']
        require(key not in answers, f'{world}: duplicate reason record {key}')
        fields = {'guide': guide_text, 'text': items[key[0]]['text'], 'label': key[1]}
        prompt, leaked = asking_reason_prompt(SIM_USER_REASON_PROMPT, fields, exact_text, windows, deleted, retained_offsets)
        reason = None
        hashes = row['request_hashes']
        require((not hashes if leaked else len(hashes) in (1, 2)), f'{world}: inconsistent reason request attempts for {key}')
        for attempt, digest in enumerate(hashes):
            require(reason is None, f'{world}: valid reason was retried for {key}')
            request = {'model': 'Qwen/Qwen3.8-27B', 'system': '', 'user': prompt, 'json_mode': True,
                       'logprobs': False, 'max_tokens': 300,
                       'cache_scope': f'task13:{world}:{trials["input_sha256"]}:{key[0]}:{key[1]}:{attempt}'}
            canonical = json.dumps(request, ensure_ascii=False, separators=(',', ':'), sort_keys=True).encode('utf-8')
            require(sha256(canonical).hexdigest() == digest, f'{world}: reason request differs for {key}')
            raw = raw_response(root, digest)
            content = ((raw.get('choices') or [{}])[0].get('message') or {}).get('content') or ''
            try:
                payload = json.loads(content)
            except ValueError:
                payload = None
            answer = payload.get('reason') if isinstance(payload, dict) else None
            attempt_leaked = (deletion_leak(content, exact_text, windows, deleted)
                              or any(deletion_leak(value, exact_text, windows, deleted)
                                     for value in response_strings(payload)))
            leaked |= attempt_leaked
            if (not attempt_leaked and isinstance(answer, str) and answer.strip() and len(answer) <= 60
                    and payload.keys() == {'reason'}):
                reason = answer
        require((reason, leaked, reason is not None) == (row['reason'], row['leaked'], row['valid']),
                f'{world}: raw reason differs for {key}')
        answers[key] = reason, leaked
    return answers


def asking_rows(world, records, revision_roles, by_revision, old, items, feedback, references, labels, reasons):
    dev = {item for item, row in items.items() if row['split'] == 'dev'}
    test = {item for item, row in items.items() if row['split'] == 'test'}
    rows, boundary_rows, accuracy = [], [], {}
    sessions = defaultdict(list)
    for trial in records['trials']:
        sessions[trial['group'], trial['method'], trial['eps_true']].append(trial)
    for group in ASK_GROUPS:
        revisions = [version for version, role in revision_roles.items() if role.startswith(f'{group}-')]
        if not revisions and world == 'W3' and set(revision_roles.values()) == W3_REDUCED_ROLES:
            continue
        require(len(revisions) == 3, f'{world}/{group}: expected three asking candidates')
        require(all(dev <= by_revision[revision]['A'].keys() for revision in revisions)
                and all(test <= by_revision[revision][agent].keys() and test <= old[agent].keys()
                        for revision in revisions for agent in AGENTS),
                f'{world}/{group}: asking needs A on dev and both agents on test')
        predictions = {revision: by_revision[revision]['A'] for revision in revisions}
        predictions['none'] = dict.fromkeys(dev)
        eligible, missing = [], []
        for item in sorted(dev - set(feedback['feedback_ids'])):
            votes = {predictions[r][item] for r in revisions}
            if None in votes:
                missing.append(item)
            elif len(votes) > 1:
                eligible.append(item)
        boundary = {'eligible': eligible, 'missing_prediction': missing, 'dev_count': len(dev)}
        require(boundary == records['boundaries'][group], f'{world}/{group}: asking boundary differs from original annotations')
        net, invalid = {}, {}
        for revision in revisions:
            counts = Counter(event(old[a][i], by_revision[revision][a][i], references[i]) for a in AGENTS for i in test)
            net[revision] = counts['fix'] - counts['regress']
            invalid[revision] = counts['invalid']
        best = max(net.values())
        correct = sorted(revision for revision in revisions if net[revision] == best) if best > 0 else ['none']
        ties = len(correct) if len(correct) > 1 else 0
        require(records['oracle']['groups'][group] == {'net': net, 'invalid': invalid, 'correct': correct, 'tie_count': ties},
                f'{world}/{group}: asking oracle differs from raw annotation outcomes')
        boundary_rows.append((world, group, len(eligible), f'{len(missing)}/{len(dev)}',
                              f'{sum(invalid.values())}/{len(test) * len(AGENTS) * len(revisions)}', ties))
        for method, noise in product(ASK_METHODS, ASK_ERRORS):
            trials = sessions[group, method, noise]
            question_counts, correct_choices, none_choices = [], 0, 0
            stops = Counter()
            invalid_reasons = leaked_answers = 0
            for trial in trials:
                answers, posterior, stop = replay_questions(predictions, eligible, labels, references, method, noise, trial['seed'])
                actual = [(answer['item_id'], answer['label'], answer['flipped']) for answer in trial['answers']]
                chosen = max(posterior, key=posterior.__getitem__)
                require(trial['eps_m'] == (0 if method == 'hard' else 0.1)
                        and actual == answers and trial['stopped_by'] == stop and trial['chosen'] == chosen
                        and posterior.keys() == trial['posterior'].keys()
                        and all(isclose(value, trial['posterior'][k], abs_tol=1e-13) for k, value in posterior.items()),
                        f'{world}/{group}/{method}/{noise}/{trial["seed"]}: asking replay differs')
                for answer in trial['answers']:
                    expected_reason = reasons[answer['item_id'], answer['label']] if group == 'R' else (None, False)
                    require((answer['reason'], answer['leaked']) == expected_reason, f'{world}: reason trace differs')
                    invalid_reasons += group == 'R' and expected_reason[0] is None
                    leaked_answers += expected_reason[1]
                question_counts.append(len(answers))
                correct_choices += chosen in correct
                none_choices += chosen == 'none'
                stops[stop] += 1
            require(len(question_counts) == 100, f'{world}/{group}/{method}/{noise}: expected 100 sessions')
            accuracy[world, group, method, noise] = correct_choices / 100
            rows.append((world, group, method, noise, number(mean(question_counts)), sorted(question_counts)[89],
                         number(correct_choices / 100, True), number(none_choices / 100, True),
                         *(number(stops[stop] / 100, True) for stop in ASK_STOPS), invalid_reasons, leaked_answers))
    return rows, boundary_rows, accuracy


def accuracy_cell(records, references, pool):
    total = len(pool)
    require(total > 0 and pool <= records.keys() and pool <= references.keys(),
            'Table 7 requires a nonempty test pool with coverage in all compared versions')
    correct = sum(records[i] == references[i] for i in pool)
    invalid = sum(records[i] is None for i in pool)
    return f'{correct / total:.2%} ({correct}/{total}，无效 {invalid})'


def e2e_test_pool(test, feedback, chosen, actual_audits):
    if chosen == 'none':
        return test - feedback, 0
    reads = [actual_audits[chosen, agent] for agent in AGENTS]
    require(all(len(ids) == len(set(ids)) == 40 and set(ids) <= test for ids in reads),
            f'{chosen}: Table 7 needs two complete k=40 test samples')
    return test - feedback - set().union(*reads), 40


def response_json(choice):
    text = choice_text(choice)
    fence = re.fullmatch(r'```(?:json)?\s*(.*?)\s*```', text, re.I | re.S)
    try:
        return json.loads(fence[1] if fence else text)
    except ValueError:
        return None


def triage_choice(root, evidence, field, allowed):
    hashes = evidence['request_hashes']
    require(len(hashes) in (1, 2), f'{field}: wrong triage attempt count')
    found = None
    for digest in hashes:
        require(found is None, f'{field}: valid triage response was retried')
        payload = response_json(raw_choice(root, digest))
        if isinstance(payload, dict) and payload.keys() == {field} and payload[field] in allowed:
            found = payload[field]
    require((found is not None) is evidence['valid'], f'{field}: raw triage response differs in validity')
    return found


def triage_vote(votes):
    counts = Counter(votes)
    gap, execution = counts['gap'], counts['execution']
    if counts[None]:
        return None
    if counts['other'] > max(gap, execution) or gap == execution == 0:
        return 'other'
    if gap == execution:
        return 'mixed'
    return 'gap' if gap > execution else 'execution'


def triage_edit(root, row, guide):
    evidence = row['R_edit']
    hashes = evidence['request_hashes']
    require(len(hashes) in (1, 2), f'{row["group_id"]}: invalid R edit attempt count')
    found = None
    headings = [title for _, title in guide_headings(guide)]
    for digest in hashes:
        require(found is None, f'{row["group_id"]}: valid R edit was retried')
        payload = response_json(raw_choice(root, digest))
        medium = payload.get('medium') if isinstance(payload, dict) else None
        fields = {'text': 150, 'applies_when': 60, 'excludes': 60}
        if (not isinstance(medium, dict) or medium.keys() != {'target_title', 'op', *fields}
                or not all(isinstance(value, str) for value in medium.values())
                or medium['op'] not in {'add_exclusion', 'add_priority', 'refine_condition', 'add_example'}
                or not all(len(medium[key]) <= limit and (key == 'excludes' or medium[key].strip())
                           for key, limit in fields.items())):
            continue
        matches = headings.count(medium['target_title'])
        if not matches:
            matches = sum(re.sub(r'^[一二三四五六七八九十\d]+[、.．][ \t]*', '', title) == '边界划分'
                          for title in headings)
        if matches == 1:
            found = medium
    require((found is not None) is evidence['valid'], f'{row["group_id"]}: R edit validity differs from raw responses')
    if found is not None:
        expected = {'edit_id': f'{row["group_id"]}-R', 'origin': 'medium', **found}
        require(evidence['edit'] == expected, f'{row["group_id"]}: R edit differs from raw response')


def triage_raw(root, world, references, guide, groups, region=None, original=None, provenance=None):
    path = root / 'runs/triage' / f'{world}.jsonl'
    audit = read_json(path.with_suffix('.complete.json'))
    require(audit['complete'] and audit['world'] == world and audit['run_sha256'] == sha256(path.read_bytes()).hexdigest(),
            f'{world}: missing or inconsistent triage completion evidence')
    if world != 'T':
        require(provenance is not None and audit['annotation_models'] == {a: provenance.models[a] for a in AGENTS},
                f'{world}: triage model binding differs from the active annotation profile')
    labels = guide_labels(guide)
    expected_groups = keys((g for g in groups if g['world'] == world), 'group_id')
    rows = keys(read_lines(path), 'group_id')
    require(rows.keys() == expected_groups.keys() and len(rows) == audit['counts']['groups'],
            f'{world}: incorrect triage group coverage')
    computed = []
    for group_id, row in rows.items():
        ids = row['item_ids']
        source = row['source']
        group = expected_groups[group_id]
        require(row['world'] == world and ids == group['item_ids'] and source == group['source'],
                f'{group_id}: triage group membership differs')
        triage_edit(root, row, guide)
        expected_pairs = {(item, agent) for item in ids for agent in AGENTS}
        correct, invalid = Counter(), Counter()
        base = {}
        missing_titles = 0
        for pair in row['pairs']:
            item, agent = pair['item_id'], pair['agent']
            key = item, agent
            require(key in expected_pairs and key not in base and pair['reference'] == references[item]
                    and pair['arms'].keys() == set(TRIAGE_CELLS), f'{group_id}: unexpected triage pair {key}')
            missing_titles += not pair['local_titles']
            for cell, record in pair['arms'].items():
                digest = record['request_hash']
                if digest is None:
                    require(cell == 'R' and not row['R_edit']['valid'], f'{group_id}/{key}: raw response missing in {cell}')
                    label = rule = reason = None
                else:
                    raw = raw_response(root, digest)
                    if provenance is not None:
                        entries = provenance.ledger.get(digest, ())
                        model = provenance.models[agent]
                        scope = ['annotate', 'socialtc', record['version_id'], item, record['rep'], record['cell']]
                        require(bool(entries) and raw.get('model') in (None, model)
                                and all(e.get('model') == model and json.loads(e['cache_scope'])[:6] == scope for e in entries),
                                f'{group_id}/{key}: triage model or ledger scope differs in {cell}')
                    label, rule, reason = annotation_payload((raw.get('choices') or [{}])[0], labels)
                require(record['valid'] is (label is not None) and record['label'] == label
                        and record.get('rule') == rule and record.get('reason') == reason,
                        f'{group_id}/{key}: annotation differs from raw response in {cell}')
                correct[cell] += label == references[item]
                invalid[cell] += label is None
                if cell == 'base':
                    base[key] = label
        require(base.keys() == expected_pairs, f'{group_id}: missing triage pairs')
        denominator = len(expected_pairs)
        rates = {cell: correct[cell] / denominator for cell in TRIAGE_CELLS}
        b, aa, local, neutral, revised = (Decimal(str(rates[c])) for c in TRIAGE_CELLS)
        margin = max(Decimal('0.30'), abs(aa - b) + Decimal('0.20'))
        control = max(b, neutral)
        qualifies = local - control >= margin, revised - control >= margin
        decision = {(True, True): 'mixed', (True, False): 'execution', (False, True): 'gap'}.get(qualifies, 'unresolved')
        reason_only = triage_choice(root, row['reason_only_request'], 'type', ('gap', 'execution'))
        require(row['decision_valid'] is True and (dict(correct), dict(invalid), rates, decision, reason_only)
                == (row['correct'], row['invalid'], row['rates'], row['decision'], row['reason_only']),
                f'{group_id}: triage metrics differ from raw responses')
        oracle, deletion = {}, {}
        for evidence in row['oracle_evidence']['pairs']:
            item, agent = evidence['item_id'], evidence['agent']
            key = item, agent
            require(key in expected_pairs and key not in oracle, f'{group_id}: unexpected oracle judgement {key}')
            if base[key] == references[item]:
                require(not evidence['queried'] and not evidence['request_hashes'] and evidence['valid'],
                        f'{group_id}: unnecessary oracle request for {key}')
                vote = 'other'
            else:
                require(evidence['queried'], f'{group_id}: missing oracle query for {key}')
                basis = triage_choice(root, evidence, 'basis', ('guide', 'inferred', 'none'))
                require(basis == evidence['basis'], f'{group_id}: oracle basis differs for {key}')
                vote = {'guide': 'execution', 'inferred': 'gap', 'none': 'other', None: None}[basis]
            require(vote == evidence['vote'], f'{group_id}: oracle vote differs for {key}')
            oracle[key] = vote
        require(oracle.keys() == expected_pairs and triage_vote(oracle.values()) == row['oracle_truth'],
                f'{group_id}: oracle group judgement differs')
        if world != 'T':
            for item, agent in expected_pairs:
                deletion[item, agent] = ('gap' if item in region[agent] else
                                          'other' if original[agent][item] == references[item] else 'execution')
            registered = row['deletion_votes']
            require(len(registered) == len(deletion)
                    and {(v['item_id'], v['agent']): v['vote'] for v in registered} == deletion
                    and triage_vote(deletion.values()) == row['deletion_truth'],
                    f'{group_id}: deletion group judgement differs')
        computed.append((group_id, source, ids, correct, invalid, missing_titles, decision, reason_only, oracle, deletion))
    return computed


def triage_name(vote):
    return vote if vote is not None else 'invalid'


def triage_ratio(correct, total):
    return f'{correct}/{total} ({correct / total:.1%})' if total else '0/0（无样本）'


def triage_table(scopes):
    tables = []
    for grouped, truth_indexes in scopes:
        rows, summaries = [], []
        invalid = Counter()
        untitled = reason_failures = oracle_failures = agree = 0
        for group, source, ids, correct, bad, missing_titles, decision, reason, oracle, deletion in grouped:
            votes = triage_vote(oracle.values()), triage_vote(deletion.values()) if deletion else None
            rows.append((group, source, *(f'{correct[cell]}/{len(ids) * len(AGENTS)}' for cell in TRIAGE_CELLS),
                         triage_name(decision), triage_name(reason),
                         triage_name(votes[1]) if deletion else '—', triage_name(votes[0])))
            invalid.update(bad)
            untitled += missing_titles
            reason_failures += reason is None
            oracle_failures += sum(value is None for value in oracle.values())
            agree += bool(deletion) and votes[0] is not None and votes[0] == votes[1]
        summaries.append('无效标注数为 ' + '、'.join(f'{cell} {invalid[cell]}' for cell in TRIAGE_CELLS)
                         + f'。无章节可提示的 L 标注 {untitled} 对。')
        summaries.append(f'无效五格判定 0 组。无效理由判定 {reason_failures} 组。无效 oracle 判断 {oracle_failures} 对。')
        if len(truth_indexes) == 2:
            summaries.append(f'两种真值的一致率为 {triage_ratio(agree, len(grouped))}。')
            for entry in grouped:
                oracle, deletion = (triage_vote(entry[index].values()) for index in (8, 9))
                if oracle != deletion:
                    summaries.append(f'- {entry[0]} 的删除区域真值为 {deletion}，oracle 规则表真值为 {triage_name(oracle)}。')
        for truth_index, method_index, samples in product(truth_indexes, (6, 7), (False, True)):
            matrix = Counter()
            for entry in grouped:
                truth = entry[truth_index]
                votes = ([triage_vote(truth[item, agent] for agent in AGENTS) for item in entry[2]]
                         if samples else [triage_vote(truth.values())])
                matrix.update((vote, entry[method_index]) for vote in votes)
            agreed = sum(matrix[v, v] for v in TRIAGE_VOTES if v is not None)
            summaries.append(f'准确率 {triage_ratio(agreed, matrix.total())}。行是真值，列是分流结果。')
            rows.extend((triage_name(v), *(matrix[v, predicted] for predicted in TRIAGE_VOTES)) for v in TRIAGE_VOTES)
        tables.append((rows, summaries))
    return tables


def related_t_seed_groups(root, refs, guide):
    groups = {row['group_id']: set(row['item_ids']) for row in read_lines(root / 'results/groups.jsonl')
              if row['world'] == 'T' and row['source'] == 'seed'}
    rows = [row for row in read_lines(root / 'runs/triage/T.jsonl') if row['source'] == 'seed']
    require({row['group_id'] for row in rows} == groups.keys() and len(rows) == len(groups),
            'T seed triage does not cover the recorded seed groups')
    labels = guide_labels(guide)
    eligible = []
    for row in rows:
        group = row['group_id']
        expected = {(i, agent) for i in groups[group] for agent in AGENTS}
        correct = Counter()
        for pair in row['pairs']:
            item = pair['item_id']
            key = item, pair['agent']
            require(key in expected, f'{group}: unexpected or duplicate triage pair {key}')
            expected.remove(key)
            for cell, record in pair['arms'].items():
                digest = record['request_hash']
                if digest is not None:
                    label, _, _ = annotation_payload(raw_choice(root, digest), labels)
                    require(record['valid'] is (label is not None) and record['label'] == label,
                            f'{group}: triage response differs for {key} {cell}')
                    correct[cell] += label == refs[item]
        require(not expected, f'{group}: missing seed triage pairs')
        if not row['decision_valid']:
            require(row['decision'] is None, f'{group}: invalid triage marked as decided')
            continue
        n = len(row['pairs'])
        base, aa, local, neutral, revised = (Decimal(str(correct[c] / n)) for c in ('base', 'AA', 'L', 'N', 'R'))
        threshold = max(Decimal('0.30'), abs(aa - base) + Decimal('0.20'))
        control = max(base, neutral)
        execution, gap = local - control >= threshold, revised - control >= threshold
        decision = {(True, True): 'mixed', (True, False): 'execution', (False, True): 'gap'}.get((execution, gap), 'unresolved')
        require(decision == row['decision'], f'{group}: raw triage decision differs')
        if execution:
            eligible.append(group)
    return sorted(eligible)


def t_acceptance(root, items, references):
    guide = root / 'guides/T/G.md'
    evidence = read_json(root / 'runs/accept/T.json')
    eligible = related_t_seed_groups(root, references, guide)
    require(eligible == sorted(evidence['prerequisites']['eligible_group_ids']), 'T eligibility differs from raw triage')
    if not eligible:
        require(evidence['result']['status'] == 'no_eligible_groups' and not evidence['iav_verify_ids'],
                'T evidence is inconsistent with the execution branch stopping condition')
        path = root / 'results/table6_accept.md'
        require('T 的 seed 分流中 execution 和 mixed 组均为 0。执行修正验证停止。' in path.read_text(encoding='utf-8'),
                'Table 6 is missing the T stop condition')
        return [], []
    test = {i for i in items if items[i]['split'] == 'test'}
    before = {agent: annotation_cell(root, 'toxicn', 'G', agent, 0, 'base', set(items), guide) for agent in AGENTS}
    after = {agent: annotation_cell(root, 'toxicn', 'G', agent, 0, CONFIG, test, guide) for agent in AGENTS}
    proxy_before = annotation_cell(root, 'toxicn', 'G', 'PROXY', 0, 'base', test, guide)
    proxy_after = annotation_cell(root, 'toxicn', 'G', 'PROXY', 0, CONFIG, test, guide)
    config_path = root / 'deliver/T' / f'{CONFIG}.txt'
    config = config_path.read_text(encoding='utf-8').strip()
    checklists = keys(read_lines(root / 'runs/exec_config/T.jsonl'), 'group_id')
    require(checklists.keys() == set(eligible), 'T checklist groups differ from eligible groups')
    raw_text = [choice_text(raw_choice(root, row['request_hash'])) for row in checklists.values()]
    require(config == '\n\n'.join(raw_text) and all(0 < len(line) <= 150 for line in raw_text),
            f'{config_path}: checklist differs from original responses')
    cases = dict(iav_inputs(test, items, before, after, proxy_before, proxy_after,
                           dict.fromkeys(test, 0), set(), config, references))
    draws = {}
    reads = []
    for agent in AGENTS:
        ranks, strata, outcomes, changed = cases[agent]
        prefix, audit = draw_sample(ranks['iav'], strata, 40, 0)
        sample = [*prefix, *(i for group in audit.values() for i in group)]
        observed = evidence['audits'][agent]
        require(observed['prefix'] == prefix and observed['audit'] == audit
                and [row['item_id'] for row in observed['observed']] == sample,
                f'T/{agent}: Task 15 sample differs from independent draw')
        reads.extend(sample)
        draws[agent] = sample, estimates(prefix, audit, strata, outcomes, changed)
    require(set(reads) == set(evidence['iav_verify_ids']), 'T Task 15 read set differs from independent draw')
    return [table6_row('T', CONFIG, acceptance(cases, draws))], reads


def load_dataset(root, dataset, split_counts):
    items = keys(read_lines(root / 'data' / f'{dataset}.jsonl'), 'id')
    require(Counter(row['split'] for row in items.values()) == split_counts
            and all(row['dataset'] == dataset for row in items.values()), f'{dataset}: invalid frozen dataset')
    return items


def preflight(root):
    paths = [*(f'results/{name}' for name in TABLES), 'data/socialtc.jsonl', 'data/toxicn.jsonl',
             'data/refs.jsonl', 'guides/G.md', 'guides/T/G.md', 'results/groups.jsonl',
             'results/regions.json', 'results/feedback_used.json', 'results/revision_manifest.json',
             'guides/deletions.json', 'runs/ref_access.jsonl', 'runs/ledger.jsonl', 'runs/triage/T.jsonl',
             'runs/triage/T.complete.json', 'runs/accept/T.json']
    for world in WORLDS:
        paths.extend((f'guides/{world}/G-{world[1:]}.md', f'guides/{world}/rules.json',
                      f'runs/candidates/{world}.json', f'runs/iav/{world}/trials.jsonl',
                      f'runs/asking/{world}/trials.json', f'runs/asking/{world}/r_eig_eps01_seed0.json',
                      f'runs/asking/{world}/reason_cache.json', f'runs/triage/{world}.jsonl',
                      f'runs/triage/{world}.complete.json',
                      f'runs/accept/{world}.json'))
    return [name for name in paths if not (root / name).is_file()]


def t_baseline_check(root):
    items = load_dataset(root, 'toxicn', {'seed': 60, 'dev': 170, 'test': 170})
    test = {item for item in items if items[item]['split'] == 'test'}
    guide = root / 'guides/T/G.md'
    total = invalid = 0
    for agent in AGENTS:
        for rep in (0, 1):
            records = annotation_cell(root, 'toxicn', 'G', agent, rep, 'base', test if rep else set(items), guide)
            total += len(records)
            invalid += sum(value is None for value in records.values())
    access = Counter((row['purpose'], row['caller']) for row in reference_log(root) if row['item_id'] in items)
    print(f'T raw baseline: {total} annotations; {invalid} invalid')
    groups_path = root / 'results/groups.jsonl'
    if groups_path.is_file():
        groups = Counter(row['source'] for row in read_lines(groups_path) if row['world'] == 'T')
        print(f'T recorded groups: {groups.total()} ({groups["seed"]} seed, {groups["eval"]} eval)')
    for (purpose, caller), count in sorted(access.items()):
        print(f'T access: {purpose} {caller}: {count}')


def recompute(root):
    from hai import refs

    social = load_dataset(root, 'socialtc', {'seed': 60, 'dev': 306, 'test': 306})
    provenance = SocialAnnotationProvenance(root, social)
    toxic = load_dataset(root, 'toxicn', {'seed': 60, 'dev': 170, 'test': 170})
    manifest = read_json(root / 'results/revision_manifest.json')
    feedback = read_json(root / 'results/feedback_used.json')
    require(manifest.keys() == set(WORLDS) == feedback.keys(), 'manifest and feedback must cover W1–W3')
    xing_w2 = w2_xing_route(root, manifest)
    log = reference_log(root)
    refs.REFS_PATH = root / 'data/refs.jsonl'
    refs.ACCESS_LOG_PATH = root / 'runs/ref_access.jsonl'
    references = {item: refs.get(item, 'oracle_eval') for item in (*social, *toxic)}
    test = {item for item in social if social[item]['split'] == 'test'}
    oracle = {item for item in social if social[item]['split'] != 'seed'}
    locations = {'G': root / 'guides/G.md'} | {f'G-{w[1:]}': root / 'guides' / w / f'G-{w[1:]}.md' for w in WORLDS}
    base = {(version, agent, rep): annotation_cell(root, 'socialtc', version, agent, rep, 'base',
                                                     set(social) if rep == 0 else test, guide, provenance=provenance)
            for version, guide in locations.items() for agent in AGENTS for rep in (0, 1)}
    t1, regions = table1(social, references, base)
    require(regions == read_json(root / 'results/regions.json'), 'results/regions.json differs from independently recomputed regions')
    require(all(max(len(set(ids) & oracle) for ids in region.values()) >= 20 for region in regions.values()),
            'registered world fails minimum of 20 dev+test errors in at least one agent')
    t2, t4, t6, t7 = [], [], [], []
    asking_boundaries, asking_accuracy = [], {}
    triaged = []
    groups = list(read_lines(root / 'results/groups.jsonl'))
    detection_rows, estimation_rows = defaultdict(list), defaultdict(list)
    decisions, task15, scope_fallbacks = Counter(), Counter(), Counter()
    intervals, asked = [], []
    all_feedback = set()
    seen_versions = set(locations)
    for world in WORLDS:
        version = f'G-{world[1:]}'
        guide = locations[version]
        entry = manifest[world]
        revisions = entry['revisions']
        labels = set(entry['deletion_labels'])
        reduced = world == 'W3' and {row['role'] for row in revisions} == W3_REDUCED_ROLES and len(revisions) == 4
        require(len(labels) == 2 and labels <= set(guide_labels(guide)) and (len(revisions) == 7 or reduced)
                and all(sum(row['role'] == role for row in revisions) == 1 for role in ('baseline', 'R-medium')),
                f'{world}: inconsistent revision manifest')
        rules = read_json(guide.with_name('rules.json'))
        candidates = read_json(root / 'runs/candidates' / f'{world}.json')
        require(candidates['world'] == world and candidates['complete'], f'{world}: incomplete scope raw evidence')
        registration = regions[f'region_{world[1:]}']
        feedback_record = feedback[world]
        excluded = set(feedback_record['feedback_ids'])
        fill = set(feedback_record['fill_ids'])
        baseline_ids = set(feedback_record['baseline_ids'])
        n_fill = len(fill)
        q = len(baseline_ids)
        require(excluded == fill | baseline_ids and n_fill == feedback_record['n_fill'] and q == n_fill + 50
                and q == len(feedback_record['baseline_ids']) and n_fill == len(feedback_record['fill_ids'])
                and all(social[i]['split'] == 'dev' for i in excluded), f'{world}: inconsistent feedback register or Q')
        all_feedback.update(excluded)
        before = {agent: base[version, agent, 0] for agent in AGENTS}
        original = {agent: base['G', agent, 0] for agent in AGENTS}
        triaged.extend(triage_raw(root, world, references, guide, groups, registration, original, provenance))
        proxy_before = oracle_cell(root, world, version, 'PROXY', 0, oracle, test, guide, provenance, xing_w2=xing_w2)
        cases, revisions_annotations = {}, {}
        for row in revisions:
            revision = row['revision_id']
            require(re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]*', revision) and revision not in seen_versions,
                    f'{world}: invalid or duplicate revision ID {revision}')
            seen_versions.add(revision)
            new_guide = (root / row['guide']).resolve()
            require(new_guide.is_relative_to(root / 'guides'), f'{revision}: guide outside guides/')
            after = {agent: oracle_cell(root, world, revision, agent, 0, oracle, test, new_guide, provenance)
                     for agent in AGENTS}
            repeated = {agent: oracle_cell(root, world, revision, agent, 1, oracle, test, new_guide, provenance)
                        for agent in AGENTS if world == 'W2' and row['role'] in ('baseline', 'R-medium')}
            revisions_annotations[revision] = after
            t2.extend(table2_rows(world, revision, labels, oracle - excluded, test, registration,
                                  before, after, repeated, references))
            proxy_after = oracle_cell(root, world, revision, 'PROXY', 0, oracle, test, new_guide, provenance, xing_w2=xing_w2)
            edit = row['edit']
            scope = load_scope(root, candidates, row, social, test, guide, provenance.ledger, scope_fallbacks)
            related = related_categories(edit, guide, rules)
            for agent, case in iav_inputs(test, social, before, after, proxy_before, proxy_after, scope, related, edit['text'], references):
                cases[revision, agent] = case

        draws, interval = check_iav_world(root / 'runs/iav' / world / 'trials.jsonl', world, cases, detection_rows, estimation_rows)
        intervals.append(interval)
        handoff = read_json(root / 'runs/accept' / f'{world}.json')
        actual_audits = {}
        for audit in handoff['audits']:
            pair = audit['revision_id'], audit['agent']
            require(pair in draws and pair not in actual_audits and audit['world'] == world
                    and (audit['k'], audit['seed']) == (40, 0), f'{world}: unexpected Task 15 audit {pair}')
            actual_audits[pair] = [row['item_id'] for row in audit['observed']]
            ids = [*audit['prefix'], *(i for group in audit['audit'].values() for i in group)]
            require(ids == actual_audits[pair] == draws[pair][0], f'{world}: Task 15 sample differs for {pair}')
        require(actual_audits.keys() == draws.keys(), f'{world}: incomplete Task 15 audit coverage')
        read_ids = {i for sample in actual_audits.values() for i in sample}
        require(read_ids == set(handoff['iav_verify_ids']), f'{world}: Task 15 read set differs from case samples')
        task15.update(i for sample in actual_audits.values() for i in sample)
        current_decisions = {}
        for row in revisions:
            revision = row['revision_id']
            decision = acceptance({agent: cases[revision, agent] for agent in AGENTS},
                                  {agent: draws[revision, agent] for agent in AGENTS})
            decisions[decision[:2]] += 1
            current_decisions[revision] = decision[0]
            t6.append(table6_row(world, revision, decision))
        revision_roles = {row['revision_id']: row['role'] for row in revisions}
        asks, selected, n_q, sessions = ask_inputs(root, world, feedback_record, social, revision_roles)
        reason_lookup = asking_reasons(root, world, sessions, social, guide)
        task4_rows, boundaries, accuracy = asking_rows(world, sessions,
            revision_roles, revisions_annotations, before, social,
            feedback_record, references, guide_labels(guide), reason_lookup)
        t4.extend(task4_rows)
        asking_boundaries.extend(boundaries)
        asking_accuracy.update(accuracy)
        asked.extend(asks)
        require(selected == 'none' or selected in current_decisions, f'{world}: selected unknown revision {selected}')
        baseline = next(row['revision_id'] for row in revisions if row['role'] == 'baseline')
        e2e_pool, k_budget = e2e_test_pool(test, excluded, selected, actual_audits)
        delivered = revisions_annotations[selected] if current_decisions.get(selected, False) else before
        for agent in AGENTS:
            cells = [accuracy_cell(record, references, e2e_pool) for record in
                     (before[agent], base['G', agent, 0], delivered[agent], revisions_annotations[baseline][agent])]
            t7.append((world, agent, *cells, 60 + n_fill + n_q + k_budget, 60 + len(excluded)))
    for accepted, name in ((True, '接受'), (False, '待审')):
        t6.append((name, decisions[accepted, True], decisions[accepted, False]))
    for method, noise in product(ASK_METHODS, ASK_ERRORS):
        shared = [world for world in WORLDS if all((world, group, method, noise) in asking_accuracy for group in ASK_GROUPS)]
        r, l = (mean(asking_accuracy[world, group, method, noise] for world in shared) for group in ASK_GROUPS)
        t4.append((method, noise, number(r, True), number(l, True), f'{(r - l) * 100:+.2f}'))
    t4.extend(asking_boundaries)
    t_triaged = triage_raw(root, 'T', references, root / 'guides/T/G.md', groups)
    t5, t5_summary = [], [f'共完成 {len(triaged) + len(t_triaged)} 个组的分流记录。']
    for rows, summaries in triage_table(((triaged, (9, 8)), (t_triaged, (8,)))):
        t5.extend(rows)
        t5_summary.extend(summaries)
    t_rows, t_samples = t_acceptance(root, toxic, references)
    t6.extend(t_rows)
    log_problems = audit_reference_log(log, intervals, asked, all_feedback, social | toxic, t_samples, task15)
    return (dict(zip(TABLES, (t1, t2, table3_rows(detection_rows, estimation_rows), t4, t5, t6, t7), strict=True)),
            log_problems, scope_fallbacks, t5_summary)


def iav_access_order(path):
    for row in read_lines(path):
        if row['type'] == 'detection':
            caller = '_random_outcomes' if row['method'] == 'random' else '_ranked_outcomes'
            yield from ((caller, item) for item in row['selected'])
        elif row['type'] == 'estimation':
            yield from (('_audit_outcomes', item) for item in row['prefix'])
            for ids in row['audit'].values():
                yield from (('_audit_outcomes', item) for item in ids)


def check_stage_access(log_path, trial_path, start, end, acceptance_ids):
    """Stream the published world interval, plus the Task 15 caller sequence."""
    expected = iter(iav_access_order(trial_path))
    acceptance_ids = list(acceptance_ids)
    require(bool(acceptance_ids), 'W2: acceptance has no reference reads')
    recent = deque(maxlen=len(acceptance_ids))
    complete_matches = 0
    verified = 0
    outcome_callers = {'_random_outcomes', '_ranked_outcomes', '_audit_outcomes'}
    with log_path.open('rb') as source:
        for line in source:
            if not line.endswith(b'\n'):
                break
            row = json.loads(line)
            caller = row['caller'].rsplit('.', 1)[-1]
            if not row['item_id'].startswith('socialtc-'):
                continue
            if row['purpose'] not in ('oracle_eval', 'iav_verify'):
                continue
            time = datetime.fromisoformat(row['time'])
            within = start <= time <= end
            require(not (within and row['purpose'] == 'oracle_eval'
                        and (caller in outcome_callers or row['caller'].startswith('run_iav.'))),
                    'W2: IAV performed an oracle_eval read')
            if row['purpose'] != 'iav_verify':
                continue
            if within and caller in outcome_callers:
                verified += 1
                require(next(expected, None) == (caller, row['item_id']),
                        f'W2: IAV reference order differs at read {verified}')
            if time >= end and caller == 'verify_case':
                recent.append(row['item_id'])
                if len(recent) == len(acceptance_ids) and recent[0] == acceptance_ids[0]:
                    complete_matches += list(recent) == acceptance_ids
    require(next(expected, None) is None, 'W2: incomplete IAV reference read sequence')
    require(complete_matches == 1, f'W2: expected one attributable Task 15 read sequence, found {complete_matches}')
    return verified, len(acceptance_ids)


def audit_w2_iav(root, *, write_partial=False):
    from hai import refs

    world = 'W2'
    version = 'G-2'
    trial_file = root / 'runs/iav/W2/trials.jsonl'
    source_path = root / 'runs/iav/W2/k40_seed0.json'
    acceptance_path = root / 'runs/accept/W2.json'
    required = (trial_file, source_path, acceptance_path, root / 'runs/proxy_routes/W2.json')
    missing = [str(path.relative_to(root)) for path in required if not path.is_file()]
    require(not missing, f'W2 stage: missing {", ".join(missing)}')
    manifest = read_json(root / 'results/revision_manifest.json')
    require(w2_xing_route(root, manifest), 'W2 stage requires the active Xing route')
    revisions = manifest[world]['revisions']
    run = read_json(source_path)
    with trial_file.open('rb') as trials:
        require(file_digest(trials, 'sha256').hexdigest() == run['trials_sha256'], 'W2: IAV trial file hash differs')
    handoff = read_json(acceptance_path)
    require(handoff['world'] == world and handoff['audits'] == run['cases']
            and handoff['iav_source'] == source_path.relative_to(root).as_posix()
            and handoff['iav_source_sha256'] == sha256(source_path.read_bytes()).hexdigest(),
            'W2: Task 15 source binding differs from the published IAV handoff')

    items = load_dataset(root, 'socialtc', {'seed': 60, 'dev': 306, 'test': 306})
    test = {i for i in items if items[i]['split'] == 'test'}
    oracle = {i for i in items if items[i]['split'] != 'seed'}
    ref_path, log_path = refs.REFS_PATH, refs.ACCESS_LOG_PATH
    with TemporaryDirectory() as directory:
        refs.REFS_PATH = root / 'data/refs.jsonl'
        refs.ACCESS_LOG_PATH = Path(directory) / 'w2-stage-oracle-eval.jsonl'
        try:
            with refs.access_log_session():
                references = {item: refs.get(item, 'oracle_eval') for item in sorted(test)}
        finally:
            refs.REFS_PATH, refs.ACCESS_LOG_PATH = ref_path, log_path
    provenance = SocialAnnotationProvenance(root, items)
    guide = root / 'guides/W2/G-2.md'
    candidates = read_json(root / 'runs/candidates/W2.json')
    require(candidates['world'] == world and candidates['complete'] is True
            and candidates['publication'] == manifest[world], 'W2: D10 candidate publication incomplete or changed')
    rules = read_json(guide.with_name('rules.json'))
    before = {agent: annotation_cell(root, 'socialtc', version, agent, 0, 'base', set(items), guide,
                                    provenance=provenance) for agent in AGENTS}
    proxy_old = oracle_cell(root, world, version, 'PROXY', 0, oracle, test, guide, provenance, xing_w2=True)
    cases, components, new_labels = {}, {}, {}
    scope_fallbacks = Counter()
    for revision in revisions:
        revision_id = revision['revision_id']
        new_guide = (root / revision['guide']).resolve()
        require(new_guide.is_relative_to(root / 'guides'), f'{revision_id}: guide outside guides/')
        after = {agent: oracle_cell(root, world, revision_id, agent, 0, oracle, test, new_guide, provenance)
                 for agent in AGENTS}
        new_labels[revision_id] = after
        proxy_new = oracle_cell(root, world, revision_id, 'PROXY', 0, oracle, test, new_guide, provenance, xing_w2=True)
        scope = load_scope(root, candidates, revision, items, test, guide, provenance.ledger, scope_fallbacks)
        edit = revision['edit']
        details = {}
        for agent, case in iav_inputs(test, items, before, after, proxy_old, proxy_new, scope,
                                      related_categories(edit, guide, rules), edit['text'], references, evidence=details):
            cases[revision_id, agent] = case
        components[revision_id] = details
    detection_rows, estimation_rows = defaultdict(list), defaultdict(list)
    draws, (start, end, _) = check_iav_world(trial_file, world, cases, detection_rows, estimation_rows, stage=True)
    require((start, end) == (datetime.fromisoformat(run['started_utc']), datetime.fromisoformat(run['finished_utc'])),
            'W2: trial interval differs from the handoff')
    seen, audited_ids = set(), []
    for row in handoff['audits']:
        revision, agent = row['revision_id'], row['agent']
        key = revision, agent
        require(key in draws and key not in seen and (row['world'], row['k'], row['seed']) == (world, 40, 0),
                f'W2: invalid acceptance case {key}')
        seen.add(key)
        ranks, strata, outcomes, _ = cases[key]
        prefix, audit = draw_sample(ranks['iav'], strata, 40, 0)
        sample, calculated = draws[key]
        require(row['prefix'] == prefix and row['audit'] == audit and row['strata'] == strata
                and row['N_S2'] == sum(h == 'S2' for h in strata.values()), f'{key}: acceptance sample or strata differ')
        detail = components[revision]
        require(row['proxy_model'] == XING_PROXY_MODEL
                and row['inputs']['proxy_route'] == 'runs/proxy_routes/W2.json'
                and all(row['inputs'][name] == annotation_path(root, 'socialtc', candidate, 'PROXY', 0, 'oracle-xing')
                        .relative_to(root).as_posix() for name, candidate in (('proxy_old', version), ('proxy_new', revision)))
                and row['components'] == {i: detail[agent, i][0] for i in test}
                and row['iav_score'] == {i: detail[agent, i][1] for i in test},
                f'{key}: acceptance source or scoring evidence differs')
        check_draw_estimates(row, calculated, key)
        observations = [{'revision_id': revision, 'agent': agent, 'item_id': i,
                         'old': before[agent][i], 'new': new_labels[revision][agent][i],
                         'ref': references[i], 'kind': outcomes[i]} for i in sample]
        require(row['observed'] == observations, f'{key}: acceptance observations differ from raw labels')
        audited_ids.extend(sample)
    require(seen == cases.keys() and handoff['iav_verify_ids'] == sorted(set(audited_ids)),
            'W2: incomplete acceptance read set')
    results = []
    for revision in revisions:
        rid = revision['revision_id']
        pairs = {agent: cases[rid, agent] for agent in AGENTS}
        accepted, good, failures = acceptance(pairs, {agent: draws[rid, agent] for agent in AGENTS})
        results.append({'world': world, 'revision_id': rid, 'decision': 'accept' if accepted else 'pending',
                        'failures': failures, 'truly_good': good, 'N': len(test),
                        'N_S2': sum(h == 'S2' for h in pairs['A'][1].values()),
                        'invalid': {agent: sum(value == 'invalid' for value in pairs[agent][2].values())
                                    for agent in AGENTS}})
    require(handoff['results'] == results, 'W2: acceptance decisions differ')
    iav_reads, acceptance_reads = check_stage_access(root / 'runs/ref_access.jsonl', trial_file, start, end, audited_ids)
    print(f'W2 stage: {len(cases)} cases, {len(test)} test IDs, {len(revisions) * len(test)} D10 scores, '
          f'{scope_fallbacks.total()} Scope fallbacks')
    print(f'W2 stage: {iav_reads} IAV and {acceptance_reads} Task 15 accesses, all k={GRID_K}, '
          f'{len(results)} decisions, {len(NONCRITICAL_ESTIMATE_DIFFS)} noncritical k10/k80 estimate differences')
    print('W2 stage estimate-difference groups:',
          dict(Counter((issue[0][0], issue[0][1], issue[0][2]) for issue in NONCRITICAL_ESTIMATE_DIFFS)))
    for issue in NONCRITICAL_ESTIMATE_DIFFS[:20]:
        print('W2 stage noncritical estimate difference:', issue)
    for row in results:
        print(row['revision_id'], row['decision'], f'truly_good={row["truly_good"]}', f'N_S2={row["N_S2"]}')
    return detection_rows, estimation_rows, results, iav_reads, acceptance_reads, len(test), len(revisions)


def write_w2_partial(root, audited):
    detection_rows, estimation_rows, results, iav_reads, acceptance_reads, n_test, n_revisions = audited
    rows = table3_rows(detection_rows, estimation_rows)
    require(len(rows) == 20, 'W2: unexpected partial Table 3 row count')

    def markdown(values):
        return '| ' + ' | '.join(map(str, values)) + ' |'

    table = [
        '# Table 3｜W2 阶段结果（独立复算）', '',
        '仅覆盖 W2 的 7 个修订 × A/B，共 14 个组合。完整 Table 3 仍缺 W1/W3。', '',
        '| 方法 | k | 回归检出数 | 修复检出数 | 至少检出 1 条回归的比例 | 首条回归位置中位数 | 无效数 |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: |',
        *(markdown(row) for row in rows[:12]), '',
        '| k | 估计指标 | 平均绝对误差 | 上界覆盖率 | 平均区间宽度 |',
        '| ---: | --- | ---: | ---: | ---: |',
        *(markdown(row) for row in rows[12:18]), '',
        '| k | 回归检出数差 | 修复检出数差 | 至少检出 1 条回归的比例差 | 首条回归位置中位数差 | 无效数差 |',
        '| ---: | ---: | ---: | ---: | ---: | ---: |',
        *(markdown(row) for row in rows[18:]), '',
        '差值为 iav 减去 iav_noinfo。每个组合等权；random 先在组合内汇总 200 次。',
        '首条回归位置只统计实际检出的试次。估计行只列 k=20、40；逐试次记录另含 k=10、80。',
        '复算来源：冻结 test、原始标注缓存、D10 Scope、逐试次记录及参考访问日志。',
        '复算覆盖与修复前差异见 [独立复算记录](recompute_diff.md)。', '',
    ]
    (root / 'results/table3_W2_partial.md').write_text('\n'.join(table), encoding='utf-8')
    groups = Counter((issue[0][0], issue[0][1], issue[0][2]) for issue in NONCRITICAL_ESTIMATE_DIFFS)
    report = [
        '# Task 17｜W2 阶段独立复算', '',
        '本文件只核对 W2，不代表 Task 17 全部完成。完整 Table 1–7 全世界复算仍待 W1/W3 输入。', '',
        f'- 原始输入覆盖 {n_revisions * 2} 个修订 × Agent 组合、{n_test} 条冻结 test、{n_revisions * n_test} 条 D10 Scope。',
        '- 逐试次核对 11,480 条检测、11,200 条估计、14 条真值与起止记录各一条。',
        '- 四个 k 的全部估计、k=40 seed=0 的接受输入、7 个决定，与独立整数复算一致。',
        f'- 参考访问顺序核对 IAV {iav_reads} 次、Task 15 {acceptance_reads} 次。',
        f'- 当前四个 k 的估计差异 {len(NONCRITICAL_ESTIMATE_DIFFS)} 格。修复前 k=10/80 曾有 380 格差异；k=20/40 无差异。',
        '- 修复前反例：W2-baseline/B/k80/seed0 的 fix_upper 曾记 51，精确值为 52。S1 总体 16、抽 2、命中 0 时，候选上界 13 的尾概率精确为 3/120=0.025；SciPy 浮点 cdf 给 0.024999999999999994。新产物记 52。',
        '- 修复前后的七项接受决定均为 pending；该反例不在接受所用的 k=40、seed=0 上。', '',
        '接受结果：', '',
        *(f'- {row["revision_id"]}: {row["decision"]}, truly_good={row["truly_good"]}' for row in results),
        '', '差异按修订、Agent 和 k 汇总：', '',
        *(f'- {revision}/{agent}/k={k}: {count} 格' for (revision, agent, k), count in sorted(groups.items())),
        '',
    ]
    (root / 'results/recompute_diff.md').write_text('\n'.join(report), encoding='utf-8')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=PILOT, help='pilot directory')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--t-baseline', action='store_true', help='read-only check of completed T baseline and T reference logs')
    mode.add_argument('--w2-iav', action='store_true', help='audit the completed W2 IAV and Task 15 stage without publishing a diff')
    mode.add_argument('--w2-partial', action='store_true', help='audit W2 and publish a scoped partial Table 3 and diff')
    mode.add_argument('--write-diff', action='store_true', help='write formal diff after all inputs have been audited')
    args = parser.parse_args(argv)
    root = args.root.resolve()
    try:
        if args.t_baseline:
            t_baseline_check(root)
            return 0
        if args.w2_iav:
            audit_w2_iav(root)
            return 0
        if args.w2_partial:
            write_w2_partial(root, audit_w2_iav(root))
            return 0
        missing = preflight(root)
        if missing:
            for path in missing:
                print(f'BLOCKED: missing {path}')
            print('No cells compared. A missing input is a blocked audit.')
            return 2
        tables, log_problems, scope_fallbacks, t5_summary = recompute(root)
        differences = [problem for name, rows in tables.items() for problem in compare_cells(root / 'results' / name, rows)]
        summary_prefixes = ('共完成 ', '无效标注数为 ', '无效五格判定 ', '两种真值的一致率为 ', '- ', '准确率 ')
        t5_actual = [line for line in (root / 'results/table5_triage.md').read_text(encoding='utf-8').splitlines()
                     if line.startswith(summary_prefixes)]
        if t5_actual != t5_summary:
            differences.append('table5_triage.md: invalid-count or confusion-matrix summaries differ')
        report = ['# Task 17 独立复算', '', f'表格差异 {len(differences)} 项。参考日志差异或无法归属 {len(log_problems)} 项。', '']
        for name, rows in tables.items():
            actual = table_cells(root / 'results' / name)
            compared = sum(min(len(expected), len(got)) for expected, got in zip(rows, actual))
            report.append(f'- {name}，核对范围内计划 {len(rows)} 行、实际 {len(actual)} 行，比较 {compared} 格。')
        report.extend(['- Table 3 复算 k=20、40。k=10、80 的表格格值未比较。', '- Table 4 核对 54 个主表行及汇总和边界表。'])
        report.append('- D9 下 W1、W3 的 B 只覆盖 test，跨 Agent 稳定性只用共有 test；W1、W3 的 PROXY 须有 Pro 模型证据。')
        report.append('- W2 的八个 PROXY 单元按世界路由清单统一读取。清单启用 Xing 时只用 test 上的 Xing 原始响应。')
        report.extend(['', '标注以 `runs/ann/` 的请求哈希回溯 `runs/cache/` 原始响应。世界、修订和角色由 `results/revision_manifest.json` 提供。',
                       'SocialTC 模型以活动配置为准。逐条复建请求哈希，并核对原始响应模型或请求账本中的模型证据。',
                       'D10 Scope 由 `runs/candidates/Wn.json` 的配置和请求哈希复建 test 请求，再用原始 logprobs 复算。IAV 和提问证据来自逐试次记录。',
                       f'D10 Scope 因「是」「否」均未出现而取 0.5 的样本共 {scope_fallbacks.total()} 个候选 × 样本。',
                       'Task 15 排除项由独立选样核对 `runs/accept/` 的实际访问集合。参考审计以复算读取标签前的日志为准。',
                       'Task 14 按世界区间核对每次访问的顺序；Task 15 单列。Task 13 和 14 的 oracle_eval 按日志 caller 核查。'])
        report.extend(f'- {revision}，{reason}，{count} 条。'
                      for (revision, reason), count in sorted(scope_fallbacks.items()))
        if differences or log_problems:
            report.extend(['', *(f'- {problem}' for problem in differences + log_problems)])
        print('\n'.join(report))
        if args.write_diff:
            target = root / 'results/recompute_diff.md'
            target.write_text('\n'.join(report) + '\n', encoding='utf-8')
        return int(bool(differences or log_problems))
    except (ValueError, KeyError, OSError, TypeError) as error:
        print(f'BLOCKED: {error}')
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
