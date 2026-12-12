"""路径投票：人造相关路径（零网络）。"""
from __future__ import annotations

from quant.analysis.theme_path_vote import (
    assign_stock,
    resolve_theme_universe,
    run_path_vote,
    stock_weight,
    vote_themes,
)


def test_stock_weight_modes():
    assert stock_weight(0.5, 2, "count") == 1.0
    assert abs(stock_weight(0.5, 2, "score") - 0.5) < 1e-9
    assert abs(stock_weight(0.5, 2, "board") - 0.5 * 1.5) < 1e-9


def test_assign_and_vote():
    theme_paths = {
        "光刻机": [0.1, 0.2, 0.15, 0.05, 0.1, 0.12],
        "家电": [-0.1, 0.0, -0.05, 0.02, -0.08, 0.01],
    }
    # 与光刻机同向
    stock = [0.09, 0.21, 0.14, 0.06, 0.11, 0.13]
    hit = assign_stock(stock, theme_paths, s_min=0.3)
    assert hit["assigned"] is True
    assert hit["theme"] == "光刻机"

    voted = vote_themes(
        [
            {"code": "1", "theme": "光刻机", "sim": 0.9, "lbts": 2, "assigned": True},
            {"code": "2", "theme": "光刻机", "sim": 0.8, "lbts": 1, "assigned": True},
            {"code": "3", "theme": "家电", "sim": 0.7, "lbts": 1, "assigned": True},
        ],
        mode="score",
    )
    assert voted["strongest"]["theme"] == "光刻机"
    assert voted["strongest"]["n_stocks"] == 2


def test_resolve_theme_universe_prefers_event_tree():
    nodes = [{
        "label": "机器人",
        "stocks": [{"code": "000001"}, {"code": "000002"}, {"code": "000003"}],
    }]
    gn = [{"name": "宽概念", "member_count": 500, "codes": ["600000"] * 10}]
    uni = resolve_theme_universe(
        event_nodes=nodes, gn_concepts=gn, prefer_event_tree=True, max_gn_members=400
    )
    assert uni[0]["theme"] == "机器人"
    assert uni[0]["source"] == "event_tree"
    # 宽 GN 被 max_gn_members 过滤
    assert all(u["theme"] != "宽概念" for u in uni)


def test_run_path_vote_with_overrides():
    zt = [
        {"code": "000001", "name": "A", "lbts": 2},
        {"code": "000002", "name": "B", "lbts": 1},
        {"code": "000003", "name": "C", "lbts": 1},
    ]
    universe = [
        {"theme": "主线", "codes": ["000001", "000002"], "source": "event_tree"},
        {"theme": "支线", "codes": ["600000", "600001"], "source": "gn"},
    ]
    # 主线路径
    main = [0.1, 0.2, 0.15, 0.05, 0.1, 0.12]
    side = [-0.2, 0.05, -0.1, 0.0, -0.15, 0.02]
    stock_paths = {
        "000001": [0.11, 0.19, 0.16, 0.04, 0.09, 0.13],
        "000002": [0.08, 0.22, 0.14, 0.06, 0.12, 0.11],
        "000003": list(side),  # 更像支线
    }
    theme_paths = {"主线": main, "支线": side}
    out = run_path_vote(
        zt,
        universe,
        end="2026-11-13",
        config={"min_days": 5, "s_min": 0.3, "mode": "score"},
        theme_paths_override=theme_paths,
        stock_paths_override=stock_paths,
    )
    assert out["ok"] is True
    assert out["degraded"] is False
    assert out["strongest"]["theme"] == "主线"
    assert out["n_assigned"] >= 2
