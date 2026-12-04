"""Explicit physical storage / immutable historical run identity adapter.

No existence checks or fallback reads are used. The new physical tree is nested
inside the historical 50 root; frozen files are never rewritten. Temporary
fixtures retain their own identities and cannot use a production ledger.
"""
from pathlib import Path

PROJECT_ROOT = Path('F:/HAIscope').resolve()
LEGACY_ROOT = PROJECT_ROOT / '50-实验'
OLD_PHYSICAL_ROOT = PROJECT_ROOT / '70-实验数据'
PHYSICAL_ROOT = LEGACY_ROOT / '实验数据'
LEDGER_RELATIVE = Path('费用账本/multimodel-global.json')


def _inside(path, root):
    return path == root or root in path.parents


def _path(value):
    path = Path(value).absolute()
    resolved = path.resolve()
    for root in (LEGACY_ROOT, OLD_PHYSICAL_ROOT, PHYSICAL_ROOT):
        if _inside(path, root) and not _inside(resolved, root):
            raise ValueError('Experiment path escapes its declared root.')
    return resolved


def _human_path(path):
    relative = path.relative_to(LEGACY_ROOT)
    return not relative.parts or relative.parts[0] in ('README.md', '研究结果.md', '人工审核')


def active_path(value):
    """Allow new physical I/O and human navigation; reject old experiment I/O."""
    path = _path(value)
    if _inside(path, OLD_PHYSICAL_ROOT):
        raise ValueError('Old physical experiment path is inactive; convert it explicitly.')
    if (_inside(path, LEGACY_ROOT) and not _inside(path, PHYSICAL_ROOT)
            and not _human_path(path)):
        raise ValueError('Historical experiment path is inactive; use 50-实验/实验数据 explicitly.')
    return path


def physical_path(value):
    """Explicitly map frozen 50/70 references; never search or fall back."""
    path = _path(value)
    if _inside(path, PHYSICAL_ROOT):
        return active_path(path)
    if _inside(path, OLD_PHYSICAL_ROOT):
        return active_path(PHYSICAL_ROOT / path.relative_to(OLD_PHYSICAL_ROOT))
    if _inside(path, LEGACY_ROOT) and not _human_path(path):
        return active_path(PHYSICAL_ROOT / path.relative_to(LEGACY_ROOT))
    return active_path(path)


def run_identity(run):
    """Emit the original Windows absolute identity for a new physical run."""
    path = active_path(run)
    if _inside(path, PHYSICAL_ROOT):
        return str(LEGACY_ROOT / path.relative_to(PHYSICAL_ROOT))
    return str(path)


def runtime_config(run, frozen):
    """Copy configuration, changing only its runtime ledger destination."""
    run = active_path(run)
    result = dict(frozen)
    ledger = _path(frozen['global_ledger'])
    if _inside(run, PHYSICAL_ROOT):
        allowed = tuple(root / LEDGER_RELATIVE for root in
                        (LEGACY_ROOT, OLD_PHYSICAL_ROOT, PHYSICAL_ROOT))
        if ledger not in allowed:
            raise ValueError('Migrated run must use the single migrated global ledger.')
        result['global_ledger'] = str(PHYSICAL_ROOT / LEDGER_RELATIVE)
    else:
        if _inside(ledger, LEGACY_ROOT) or _inside(ledger, OLD_PHYSICAL_ROOT):
            raise ValueError('External run cannot use a production experiment ledger.')
        result['global_ledger'] = str(active_path(ledger))
    return result


def validate_ledger_identity(ledger_path, entries):
    if active_path(ledger_path) == PHYSICAL_ROOT / LEDGER_RELATIVE:
        expected = str(LEGACY_ROOT / '2026-11-09-ToxiCN-SocialTC多模型诊断')
        if any(e.get('run') != expected for e in entries):
            raise ValueError('Migrated ledger contains a mismatched historical run identity.')
