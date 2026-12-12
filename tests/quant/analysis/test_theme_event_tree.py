"""题材事件树：标签拆分与聚类（零网络）。"""
from __future__ import annotations

from quant.analysis.theme_event_tree import (
    build_event_tree,
    normalize_theme_label,
    reasons_index,
    split_theme_labels,
)


def test_split_and_normalize():
    assert normalize_theme_label(" 机器人概念 ") == "机器人"
    assert split_theme_labels("机器人+人形机器人") == ["机器人", "人形机器人"]
    assert split_theme_labels("家电、白电") == ["家电", "白电"]
    assert split_theme_labels("") == []
    assert split_theme_labels("无") == []


def test_build_event_tree_clusters():
    stocks = [
        {"code": "000521", "name": "A", "lbts": 2, "theme": ""},
        {"code": "000533", "name": "B", "lbts": 2, "theme": ""},
        {"code": "000707", "name": "C", "lbts": 1, "theme": ""},
        {"code": "600000", "name": "D", "lbts": 1, "theme": ""},
    ]
    reasons = reasons_index([
        {"code": "000521", "reason": "冰箱出口", "theme": "家电出海"},
        {"code": "000533", "theme": "家电出海+白电"},
        {"code": "000707", "reason": "算力租赁", "theme": "算力"},
    ])
    tree = build_event_tree(stocks, reasons_by_code=reasons)
    assert tree["ok"] is True
    assert tree["degraded"] is False
    assert tree["reason_hit"] == 3
    labels = {n["label"]: n for n in tree["nodes"]}
    assert "家电出海" in labels
    assert labels["家电出海"]["count"] == 2
    assert labels["家电出海"]["max_lbts"] == 2
    assert "白电" in labels
    assert "算力" in labels
    assert len(tree["untagged"]) == 1
    assert tree["untagged"][0]["code"] == "600000"


def test_build_event_tree_degraded_without_reasons():
    stocks = [
        {"code": "000521", "name": "A", "lbts": 1, "theme": ""},
        {"code": "000533", "name": "B", "lbts": 1, "theme": ""},
    ]
    tree = build_event_tree(stocks, reasons_by_code={})
    assert tree["degraded"] is True
    assert tree["node_count"] == 0
    assert tree["reason_hit"] == 0
    assert len(tree["untagged"]) == 2
