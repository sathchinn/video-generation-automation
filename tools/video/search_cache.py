"""Query-result cache for stock media searches (Phase 3b).

Search calls against stock APIs (Pexels, Pixabay, Archive.org, ...)
are the second-largest source of redundant network work after clip
downloads. This module caches the *results* of those searches on disk
so re-runs within the TTL window skip the API round-trip entirely.

Design decisions
----------------

- **Keyed by provider + query + params.** The key is a sha256 over a
  sorted-JSON dump of everything that changes the result set. API keys
  and other secrets must NEVER be part of the keyed params — callers
  strip them before calling ``search_cache_key``.

- **One JSON file per entry, atomic writes.** Each entry is a small
  envelope ``{"saved_at": ts, "payload": ...}`` written via tempfile +
  ``os.replace`` so readers never see a torn write. No manifest, no
  locking — worst case two processes write the same key twice, which
  is harmless.

- **TTL, not invalidation.** Stock catalogues drift slowly; a 24h TTL
  keeps results fresh enough while covering the common "re-run the
  same production" case. Expired or corrupt entries are silently
  deleted and treated as a miss.

- **Faults degrade to a miss.** Any cache I/O error falls through to a
  live search. The cache must never make a search path less reliable
  than it was without it.
"""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
import time
from dataclasses import asdict, fields
from pathlib import Path
from typing import Any, Optional

from tools.video.stock_sources import Candidate, SearchFilters


# Default TTL: 24 hours, matching the staleness budget of stock
# catalogues (results drift slowly; download URLs are re-resolved or
# invalidated by the download layer on failure).
DEFAULT_TTL_SECONDS = 24 * 60 * 60

_CANDIDATE_FIELDS = {f.name for f in fields(Candidate)}


def default_search_cache_dir() -> Path:
    """Resolve the search cache directory.

    Honors ``VIDEOGEN_SEARCH_CACHE_DIR`` if set (mirrors the
    ``VIDEOGEN_CACHE_DIR`` override in clip_cache), else falls back
    to ``~/.videogen/search_cache``.
    """
    override = os.environ.get("VIDEOGEN_SEARCH_CACHE_DIR")
    if override:
        return Path(override).expanduser()
    return Path.home() / ".videogen" / "search_cache"


def search_cache_key(provider: str, query: str, params: dict[str, Any]) -> str:
    """Compute a stable cache key. ``params`` must not contain secrets."""
    raw = json.dumps(
        {"provider": provider, "query": query, "params": params},
        sort_keys=True,
        ensure_ascii=False,
        default=str,
    )
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def load_cached_search(
    key: str,
    ttl_seconds: float = DEFAULT_TTL_SECONDS,
    cache_dir: Optional[Path] = None,
) -> Optional[Any]:
    """Return the cached payload for ``key``, or None on miss.

    Expired and corrupt entries are deleted best-effort and reported
    as a miss so the caller falls back to a live search.
    """
    path = (cache_dir or default_search_cache_dir()) / f"{key}.json"
    try:
        with open(path, "r", encoding="utf-8") as f:
            envelope = json.load(f)
        saved_at = float(envelope["saved_at"])
        payload = envelope["payload"]
    except (OSError, ValueError, KeyError, TypeError):
        _unlink_quiet(path)
        return None
    if time.time() - saved_at > ttl_seconds:
        _unlink_quiet(path)
        return None
    return payload


def save_cached_search(
    key: str,
    payload: Any,
    cache_dir: Optional[Path] = None,
) -> None:
    """Persist ``payload`` for ``key`` atomically. Faults are swallowed."""
    cache_dir = cache_dir or default_search_cache_dir()
    try:
        cache_dir.mkdir(parents=True, exist_ok=True)
        tmp_fd, tmp_name = tempfile.mkstemp(
            prefix=f"{key[:12]}.", suffix=".tmp", dir=str(cache_dir)
        )
        try:
            with os.fdopen(tmp_fd, "w", encoding="utf-8") as f:
                json.dump(
                    {"saved_at": time.time(), "payload": payload},
                    f,
                    ensure_ascii=False,
                )
            os.replace(tmp_name, cache_dir / f"{key}.json")
        except Exception:
            _unlink_quiet(Path(tmp_name))
            raise
    except (OSError, TypeError, ValueError):
        # A failed save just means the next run searches live again.
        pass


def invalidate_cached_search(key: str, cache_dir: Optional[Path] = None) -> None:
    """Drop a cached entry (e.g. after its download URLs proved stale)."""
    _unlink_quiet((cache_dir or default_search_cache_dir()) / f"{key}.json")


# ----------------------------------------------------------------------
# StockSource choke point — cached fan-out search + quality guards
# ----------------------------------------------------------------------


def apply_quality_filters(
    cands: list[Candidate], filters: SearchFilters
) -> list[Candidate]:
    """Enforce requested orientation / resolution filters post-search.

    Adapters MAY ignore filters they don't understand (see
    ``stock_sources/base.py``), so this is the guard that makes the
    requested constraints actually stick. Candidates that don't report
    dimensions are kept — dropping them would silently blind whole
    sources (Archive.org, Wikimedia) that omit width/height.
    """
    out: list[Candidate] = []
    for c in cands:
        width = getattr(c, "width", 0) or 0
        height = getattr(c, "height", 0) or 0
        if width and height:
            if filters.orientation:
                actual = (
                    "landscape" if width > height
                    else "portrait" if height > width
                    else "square"
                )
                if actual != filters.orientation:
                    continue
            if filters.min_width and width < filters.min_width:
                continue
        out.append(c)
    return out


def cached_source_search(
    src: Any,
    query: str,
    filters: SearchFilters,
    ttl_seconds: float = DEFAULT_TTL_SECONDS,
) -> list[Candidate]:
    """``src.search(query, filters)`` with a TTL result cache in front.

    This is the single choke point for all StockSource consumers
    (corpus_builder, direct_clip_search): one call site each covers
    every adapter. Cache faults degrade to a live search; quality
    filters (orientation / min_width) are enforced on both the cached
    and the live path.
    """
    key = search_cache_key(src.name, query, asdict(filters))
    cached = load_cached_search(key, ttl_seconds=ttl_seconds)
    if cached is not None:
        try:
            cands = [
                Candidate(**{k: v for k, v in d.items() if k in _CANDIDATE_FIELDS})
                for d in cached
            ]
        except (TypeError, AttributeError):
            invalidate_cached_search(key)
            cands = None
        if cands is not None:
            return apply_quality_filters(cands, filters)

    cands = src.search(query, filters)
    try:
        payload = [asdict(c) for c in cands]
    except TypeError:
        payload = None  # non-dataclass stand-ins (tests) — skip caching
    if payload is not None:
        save_cached_search(key, payload)
    return apply_quality_filters(cands, filters)


def _unlink_quiet(path: Path) -> None:
    try:
        path.unlink()
    except OSError:
        pass
