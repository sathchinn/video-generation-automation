"""Shared pytest fixtures.

The persistent caches (idempotency index, search-result cache) live
under ``~/.videogen`` by default. Tests must never read another
test's — or the developer's — cache state, so every test gets its own
throwaway locations via the same env overrides production honors.
"""
from __future__ import annotations

import pytest


@pytest.fixture(autouse=True)
def _isolate_persistent_caches(monkeypatch, tmp_path):
    monkeypatch.setenv(
        "VIDEOGEN_IDEMPOTENCY_INDEX",
        str(tmp_path / "idempotency_index.json"),
    )
    monkeypatch.setenv(
        "VIDEOGEN_SEARCH_CACHE_DIR",
        str(tmp_path / "search_cache"),
    )
