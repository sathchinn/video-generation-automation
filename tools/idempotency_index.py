"""Persistent idempotency index for generated assets (Phase 3c).

``BaseTool`` has always computed an idempotency key for tools that
declare ``idempotency_key_fields`` — but nothing consumed it. This
module is the minimal consumer: a JSON index mapping
``{tool}@{version}:{key}`` to the output file of a prior successful
run. When the same tool is called again with the same key fields, the
prior output is hard-linked (or copied) to the requested
``output_path`` and the provider call is skipped entirely.

Design decisions
----------------

- **Single JSON file, lockfile-guarded, atomic writes.** Mirrors the
  clip_cache pattern: ``filelock`` when available, O_EXCL fallback
  otherwise; mutations rewrite the whole file via tempfile +
  ``os.replace``.

- **Replay requires an explicit output_path.** Tools default output
  filenames in inconsistent ways; guessing them from a cache would be
  a correctness hazard. No ``output_path`` in the inputs → no replay
  (the fresh result is still recorded).

- **Only single-artifact results are recorded.** Multi-output tools
  (image batches, thumbnail sets) can't be replayed onto one
  ``output_path`` without inventing semantics.

- **Faults degrade to a live call.** Any index I/O error means the
  provider runs as it always did.
"""
from __future__ import annotations

import json
import os
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator, Optional

try:
    import filelock  # type: ignore
    _HAVE_FILELOCK = True
except ImportError:
    _HAVE_FILELOCK = False


def default_index_path() -> Path:
    """Resolve the index file path.

    Honors ``VIDEOGEN_IDEMPOTENCY_INDEX`` if set (mirrors the
    ``VIDEOGEN_CACHE_DIR`` override in clip_cache), else falls back
    to ``~/.videogen/idempotency_index.json``.
    """
    override = os.environ.get("VIDEOGEN_IDEMPOTENCY_INDEX")
    if override:
        return Path(override).expanduser()
    return Path.home() / ".videogen" / "idempotency_index.json"


@contextmanager
def _locked(index_path: Path, timeout: float = 30.0) -> Iterator[None]:
    """Exclusive lock next to the index file (same pattern as ClipCache)."""
    lock_path = index_path.with_suffix(".lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    if _HAVE_FILELOCK:
        with filelock.FileLock(str(lock_path), timeout=timeout):
            yield
        return

    deadline = time.time() + timeout
    acquired = False
    while time.time() < deadline:
        try:
            fd = os.open(str(lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.close(fd)
            acquired = True
            break
        except FileExistsError:
            time.sleep(0.05)
    if not acquired:
        raise TimeoutError(
            f"idempotency index: could not acquire lock at {lock_path} "
            f"after {timeout}s"
        )
    try:
        yield
    finally:
        try:
            os.unlink(lock_path)
        except OSError:
            pass


def _read_index(index_path: Path) -> dict[str, Any]:
    """Read the index; a corrupt or missing file is an empty index."""
    try:
        with open(index_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _write_index(index_path: Path, entries: dict[str, Any]) -> None:
    """Rewrite the index atomically (tempfile + os.replace)."""
    index_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_fd, tmp_name = tempfile.mkstemp(
        prefix="idempotency_index.", suffix=".tmp", dir=str(index_path.parent)
    )
    try:
        with os.fdopen(tmp_fd, "w", encoding="utf-8") as f:
            json.dump(entries, f, ensure_ascii=False)
        os.replace(tmp_name, index_path)
    except Exception:
        try:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
        except OSError:
            pass
        raise


def record(
    key: str,
    artifact_path: str,
    data: dict[str, Any],
    index_path: Optional[Path] = None,
) -> bool:
    """Map ``key`` to a successful run's output file and result data.

    Returns False (without recording) when the artifact is missing or
    empty — a cache must never replay a file that was already broken.
    """
    index_path = index_path or default_index_path()
    resolved = Path(artifact_path)
    try:
        if resolved.stat().st_size == 0:
            return False
        resolved = resolved.resolve()
    except OSError:
        return False
    with _locked(index_path):
        entries = _read_index(index_path)
        entries[key] = {
            "output": str(resolved),
            "output_raw": str(artifact_path),
            "data": data,
            "recorded_at": time.time(),
        }
        _write_index(index_path, entries)
    return True


def try_replay(
    key: str,
    dest: Path,
    index_path: Optional[Path] = None,
) -> Optional[dict[str, Any]]:
    """Link/copy the stored output for ``key`` to ``dest`` if possible.

    Returns the stored result data (with path fields rewritten to
    ``dest``) on a hit, or None on a miss. Entries whose output file
    has vanished or emptied are pruned so the caller regenerates.
    """
    index_path = index_path or default_index_path()
    from tools.video.clip_cache import _link_or_copy

    with _locked(index_path):
        entries = _read_index(index_path)
        entry = entries.get(key)
        if not isinstance(entry, dict) or not entry.get("output"):
            return None
        stored = Path(entry["output"])
        try:
            if stored.stat().st_size == 0:
                raise OSError("empty stored output")
        except OSError:
            # Drift — prune and miss.
            del entries[key]
            _write_index(index_path, entries)
            return None

        dest = Path(dest)
        already_there = False
        if dest.exists():
            try:
                already_there = dest.samefile(stored)
            except OSError:
                already_there = False
            if not already_there:
                try:
                    dest.unlink()
                except OSError:
                    return None
        if not already_there:
            dest.parent.mkdir(parents=True, exist_ok=True)
            if not _link_or_copy(stored, dest):
                return None

    # Rewrite path-valued fields that pointed at the stored output so
    # the replayed result is consistent with the requested output_path.
    old_paths = {entry["output"], entry.get("output_raw")}
    data = {
        k: (str(dest) if isinstance(v, str) and v in old_paths else v)
        for k, v in dict(entry.get("data") or {}).items()
    }
    return data
