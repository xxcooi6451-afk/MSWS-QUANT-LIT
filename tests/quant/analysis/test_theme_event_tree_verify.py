"""题材事件树：次日开→收路径验证（零网络）。"""

from __future__ import annotations

from quant.analysis.theme_event_tree_verify import (
    eval_day_path,
    prices_from_bars,
    verify_event_tree,
)


def test_eval_day_path_premiums():
    row = eval_day_path(
        "000001",
        asof_close=10.0,
        next_open=10.5,
        next_close=10.2,
    )
    assert row["missing"] is False
    assert row["open_premium"] == 0.05
    assert abs(row["close_premium"] - 0.02) < 1e-9
    assert row["open_to_close"] == round(10.2 / 10.5 - 1.0, 6)
    assert row["hit_open"] is True
    assert row["hit_close"] is True
    assert row["hit_otc"] is False


def test_eval_day_path_missing_fields():
    row = eval_day_path("000001", asof_close=10.0, next_open=None, next_close=10.1)
    assert row["missing"] is True
    assert "next_open" in row["missing_fields"]
    assert row["open_premium"] is None
    assert row["open_to_close"] is None


def test_prices_from_bars_extracts_asof_and_next():
    bars = [
        {"date": "2026-11-17", "open": 9.8, "close": 10.0},
        {"date": "20261118", "open": 10.5, "close": 10.2},
    ]
    px = prices_from_bars(bars, asof_ymd="20261117", next_ymd="2026-11-18")
    assert px == {"asof_close": 10.0, "next_open": 10.5, "next_close": 10.2}


def test_verify_event_tree_aggregates_nodes():
    tree = {
        "ok": True,
        "trade_date": "20261117",
        "nodes": [
            {
                "id": "n1",
                "label": "家电出海",
                "count": 2,
                "max_lbts": 2,
                "stocks": [
                    {"code": "000521", "name": "A", "lbts": 2},
                    {"code": "000533", "name": "B", "lbts": 1},
                ],
            },
            {
                "id": "n2",
                "label": "算力",
                "count": 1,
                "max_lbts": 1,
                "stocks": [{"code": "000707", "name": "C", "lbts": 1}],
            },
        ],
    }

    def bars_fn(code, asof_ymd, next_ymd):
        assert asof_ymd == "2026-11-17"
        assert next_ymd == "2026-11-18"
        table = {
            "000521": {"asof_close": 10.0, "next_open": 10.5, "next_close": 10.2},
            "000533": {"asof_close": 20.0, "next_open": 19.0, "next_close": 19.5},
            "000707": None,
        }
        return table.get(code)

    out = verify_event_tree(tree, next_date="20261118", bars_fn=bars_fn, top_n=12)
    assert out["ok"] is True
    assert out["status"] == "done"
    assert out["asof"] == "2026-11-17"
    assert out["next_date"] == "2026-11-18"
    s = out["summary"]
    assert s["n"] == 3
    assert s["n_scored"] == 2
    assert s["n_missing"] == 1
    assert s["n_nodes"] == 2
    assert s["n_nodes_scored"] == 1
    # 家电出海：otc 一负一正，均值略负 → node_otc_pos_rate=0
    assert s["node_otc_pos_rate"] == 0.0
    node1 = out["nodes"][0]
    assert node1["label"] == "家电出海"
    assert node1["verify"]["n_scored"] == 2
    assert node1["verify"]["avg_open_premium"] is not None
    node2 = out["nodes"][1]
    assert node2["verify"]["n_scored"] == 0
    assert node2["verify"]["n_missing"] == 1


def test_verify_event_tree_requires_next_date():
    out = verify_event_tree(
        {"ok": True, "trade_date": "20261117", "nodes": []},
        next_date=None,
        bars_fn=lambda *_a: None,
    )
    assert out["ok"] is False
    assert out["error"] == "next_date_missing"


def test_verify_event_tree_incomplete_when_all_missing():
    tree = {
        "ok": True,
        "trade_date": "2026-11-17",
        "nodes": [
            {
                "label": "X",
                "count": 1,
                "max_lbts": 1,
                "stocks": [{"code": "600000", "name": "D", "lbts": 1}],
            }
        ],
    }
    out = verify_event_tree(
        tree,
        next_date="2026-11-18",
        bars_fn=lambda *_a: None,
    )
    assert out["ok"] is True
    assert out["status"] == "incomplete"
    assert out["summary"]["n_scored"] == 0
    assert out["summary"]["n_missing"] == 1
