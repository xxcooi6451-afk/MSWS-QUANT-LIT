"""P2-2：provider 跳过/失败须打 warning 级可观测（metrics 计数）。"""
from __future__ import annotations

from quant.common.metrics import get_metrics
from quant.data.providers.feed import DataFeed, FeedConfig


def test_missing_provider_increments_metrics(caplog):
    import logging

    metrics = get_metrics()
    before = metrics.snapshot()["counters"].get("feed.provider.missing", 0)
    with caplog.at_level(logging.WARNING):
        feed = DataFeed(config=FeedConfig(providers=("definitely_not_a_provider",)))
    assert feed.list_providers() == []
    after = metrics.snapshot()["counters"].get("feed.provider.missing", 0)
    assert after >= before + 1
    assert any("不存在" in r.message for r in caplog.records)
