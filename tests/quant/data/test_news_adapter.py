"""Offline tests for news source merging and deduplication."""

from __future__ import annotations

from types import SimpleNamespace

from quant.data.research.news_adapter import (
    _dedupe_news_items,
    _merge_source_results,
)


def _item(title, relevance, published_at):
    return SimpleNamespace(
        title=title,
        relevance_score=relevance,
        published_at=published_at,
    )


def test_merge_skips_failed_sources_and_dedupe_keeps_first():
    first = _item("  Same Title  ", 0.2, "2026-01-01")
    duplicate = _item("same title", 0.9, "2026-01-02")
    other = _item("Other", 0.5, "2026-01-03")

    merged = _merge_source_results(
        [[first, duplicate], RuntimeError("offline")],
        ["cls", "realtime"],
        "600519",
    )
    assert merged == [first, duplicate]

    unique = _dedupe_news_items([*merged, other], limit=2)
    assert unique == [other, first]
