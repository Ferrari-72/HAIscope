import json
import sys
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock, get_ident
from typing import TextIO

from .llm import _ledger_lock


_ROOT = Path(__file__).resolve().parents[2]
REFS_PATH = _ROOT / "data" / "refs.jsonl"
ACCESS_LOG_PATH = _ROOT / "runs" / "ref_access.jsonl"
_ALLOWED_PURPOSES = frozenset({"seed", "sim_user", "iav_verify", "group_eval", "oracle_eval"})
_LOG_LOCK = Lock()
_LOG_SESSION: ContextVar[tuple[int, Path, TextIO] | None] = ContextVar("ref_log_session", default=None)
_INDEX_LOCK = Lock()
_indexed_source = None
_labels_by_id: dict[str, str] = {}


def _source_identity(path: Path) -> tuple[Path, int, int, int, int, int]:
    stat = path.stat()
    return path, stat.st_dev, stat.st_ino, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_size


def _reference_label(path: Path, item_id: str) -> str:
    global _indexed_source, _labels_by_id
    with _INDEX_LOCK:
        identity = _source_identity(path)
        if _indexed_source != identity:
            labels = {}
            with path.open(encoding="utf-8") as source:
                for line in source:
                    row = json.loads(line)
                    labels.setdefault(row["item_id"], row["label"])
            _indexed_source, _labels_by_id = identity, labels
        return _labels_by_id[item_id]


def _session_log(path: Path) -> TextIO | None:
    current = _LOG_SESSION.get()
    if current is None:
        return None
    owner, session_path, log = current
    if owner != get_ident() or log.closed:
        return None
    if session_path != path:
        raise RuntimeError("Reference access log path changed during an active session")
    return log


@contextmanager
def access_log_session():
    """Reuse one locked, line-buffered log for a synchronous series of get calls."""
    path = ACCESS_LOG_PATH
    if _session_log(path) is not None:
        yield
        return
    with _LOG_LOCK:
        path.parent.mkdir(parents=True, exist_ok=True)
        with _ledger_lock(path.with_suffix(".lock")):
            with path.open("a", encoding="utf-8", buffering=1) as log:
                token = _LOG_SESSION.set((get_ident(), path, log))
                try:
                    yield
                finally:
                    _LOG_SESSION.reset(token)


def get(item_id: str, purpose: str) -> str:
    caller = sys._getframe(1)
    record = {
        "time": datetime.now(timezone.utc).isoformat(),
        "item_id": item_id,
        "purpose": purpose,
        "caller": f"{caller.f_globals.get('__name__', '')}.{caller.f_code.co_name}",
    }
    active_log = _session_log(ACCESS_LOG_PATH)
    if active_log is not None:
        active_log.write(json.dumps(record, ensure_ascii=False) + "\n")
    else:
        with _LOG_LOCK:
            ACCESS_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
            with _ledger_lock(ACCESS_LOG_PATH.with_suffix(".lock")):
                with ACCESS_LOG_PATH.open("a", encoding="utf-8") as log:
                    log.write(json.dumps(record, ensure_ascii=False) + "\n")

    if purpose not in _ALLOWED_PURPOSES:
        raise ValueError(f"Invalid reference access purpose: {purpose!r}")
    return _reference_label(REFS_PATH, item_id)
