"""A股转换策略池单测（与 ETF 日更隔离）。"""
from __future__ import annotations

import pytest

from quant.backtest.strategies import conversion_pool as cp


def test_upsert_list_delete(tmp_path):
    path = tmp_path / "conversion_pool.json"
    item = cp.upsert_item(
        {
            "name": "主线交接",
            "style": "handoff",
            "status": "draft",
            "symbols": ["600519", "159919", "000001"],  # 159919 ETF 应被滤掉
            "desc": "测试",
        },
        path=path,
    )
    assert item["market"] == "A_SHARE"
    assert item["symbols"] == ["600519", "000001"]
    assert len(cp.list_items(path)) == 1

    active = cp.set_status(item["id"], "active", path=path)
    assert active["status"] == "active"
    assert cp.summarize(path)["by_status"]["active"] == 1

    assert cp.delete_item(item["id"], path=path) is True
    assert cp.list_items(path) == []


def test_reject_non_ashare_market(tmp_path):
    path = tmp_path / "conversion_pool.json"
    with pytest.raises(ValueError, match="A 股个股"):
        cp.upsert_item({"name": "x", "market": "HK"}, path=path)


def test_empty_summarize(tmp_path):
    path = tmp_path / "missing.json"
    s = cp.summarize(path)
    assert s["ok"] is True
    assert s["n"] == 0
    assert s["market"] == "A_SHARE"
