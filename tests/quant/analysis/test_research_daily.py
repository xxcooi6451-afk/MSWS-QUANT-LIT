"""research_daily scoring + universe assembly (offline)."""

from __future__ import annotations

import pytest

from quant.analysis.dailyboard_hitrate_policy import sort_board_rows
from quant.analysis.research_daily import (
    _add_theme_full_pool,
    _theme_meta,
    annotate_board_freshness,
    build_daily_universe,
    enrich_board_names,
    load_daily_board,
    merge_theme_ctx,
    run_daily_board,
    save_daily_board,
    score_report,
    theme_ctx_for_symbol,
)


def test_run_daily_board_cached_short_circuit(monkeypatch, tmp_path):
    save_daily_board(
        {
            "ok": True,
            "asof": "2026-11-27",
            "items": [{"symbol": "000001", "composite": 55}],
            "n": 1,
        },
        store_dir=tmp_path,
    )

    def unexpected_research(*_args):
        raise AssertionError("cache must short circuit research")

    # 目标日与缓存一致时才允许短路；避免被真实天梯日判 stale
    monkeypatch.setattr(
        "quant.analysis.research_daily.resolve_board_asof",
        lambda _asof=None: "2026-11-27",
    )
    monkeypatch.setattr(
        "quant.analysis.research_daily.ladder_asof_ymd",
        lambda: "2026-11-27",
    )

    board = run_daily_board(research_fn=unexpected_research, store_dir=tmp_path)

    assert board["cached"] is True
    assert board["n"] == 1


def test_stale_cached_board_is_recomputed(monkeypatch, tmp_path):
    monkeypatch.setattr(
        "quant.analysis.research_daily.load_daily_board",
        lambda *_args, **_kwargs: {
            "ok": True,
            "asof": "2026-11-26",
            "items": [{"symbol": "000001"}],
        },
    )
    monkeypatch.setattr(
        "quant.analysis.research_daily.resolve_board_asof",
        lambda _asof=None: "2026-11-27",
    )
    monkeypatch.setattr(
        "quant.analysis.research_daily.ladder_asof_ymd",
        lambda: "2026-11-27",
    )
    monkeypatch.setattr(
        "quant.analysis.research_daily.build_daily_universe",
        lambda **_kwargs: {"asof": "2026-11-27", "items": [], "n": 0},
    )

    board = run_daily_board(
        research_fn=lambda *_args: pytest.fail("empty universe must not research"),
        store_dir=tmp_path,
    )

    assert board["cached"] is False
    assert board["asof"] == "2026-11-27"
    assert board["ladder_asof"] == "2026-11-27"
    assert board["stale"] is False
    assert board["n"] == 0


def test_board_freshness_marks_only_older_board_stale():
    stale = annotate_board_freshness({"asof": "2026-11-26"}, ladder="2026-11-27")
    fresh = annotate_board_freshness({"asof": "2026-11-27"}, ladder="2026-11-27")

    assert stale["stale"] is True
    assert fresh["stale"] is False


def test_run_daily_board_builds_rows_errors_and_persists(monkeypatch, tmp_path):
    universe = {
        "asof": "2026-11-28",
        "n": 3,
        "limit": 3,
        "mainline_label": "人工智能",
        "handoff_labels": [],
        "stay_labels": [],
        "enter_labels": [],
        "exit_labels": [],
        "persist_n": 0,
        "sources": {"mainline": 1},
        "items": [
            {
                "symbol": "000001",
                "name": "平安银行",
                "theme_name": "人工智能",
                "role_zh": "龙头",
                "structure_role": "leader",
                "source": "mainline",
                "theme_ctx": {
                    "theme_name": "人工智能",
                    "lifecycle": "ferment",
                    "empty": "",
                },
            },
            {"symbol": "000002", "theme_ctx": {}},
            {"symbol": "000003", "theme_ctx": {}},
        ],
    }
    monkeypatch.setattr(
        "quant.analysis.research_daily.build_daily_universe",
        lambda **_kwargs: universe,
    )

    def research(symbol, _theme_ctx):
        if symbol == "000002":
            raise RuntimeError("upstream unavailable")
        if symbol == "000003":
            return None
        return {
            "ok": True,
            "status": "ready",
            "recommendation": "positive",
            "confidence": 0.8,
            "tracks": {},
            "tradeable": True,
            "size_mult": 0.8,
            "strategy_playbook": {"action": "enter", "tradeable": True},
        }

    board = run_daily_board(
        force=True, research_fn=research, store_dir=tmp_path,
    )

    assert board["cached"] is False
    assert board["n"] == 1
    assert board["errors"] == [
        {"symbol": "000002", "error": "upstream unavailable"},
        {"symbol": "000003", "error": "invalid_payload"},
    ]
    row = board["items"][0]
    assert row["symbol"] == "000001"
    assert row["name"] == "平安银行"
    assert row["strategy_action"] == "enter"
    assert row["tradeable"] is True
    assert row["size_mult"] == 0.8
    assert row["theme_ctx"]["theme_name"] == "人工智能"
    assert "empty" not in row["theme_ctx"]
    assert board["path"].endswith(".json")
    assert board["universe"]["mainline_label"] == "人工智能"


def test_run_daily_board_requires_research_fn(monkeypatch, tmp_path):
    monkeypatch.setattr(
        "quant.analysis.research_daily.build_daily_universe",
        lambda **_kwargs: {"items": []},
    )

    with pytest.raises(ValueError, match="research_fn required"):
        run_daily_board(force=True, store_dir=tmp_path)


def test_add_theme_full_pool_orders_candidates_and_context():
    bag = {}
    theme = {
        "label": "人工智能",
        "structure": {
            "leader": {"code": "000001", "name": "旧龙头"},
            "core": [
                {"code": "000002", "name": "中军"},
                {"code": "000001", "name": "重复龙头"},
            ],
            "universe_tradeable": ["000001", "000002", "000003"],
        },
    }

    _add_theme_full_pool(
        bag,
        theme=theme,
        asof="2026-11-28",
        source="mainline",
        prio_leader=1,
        prio_core=2,
        prio_pool=3,
        extra_universe=["000003", "000004"],
        prefer_leader={"code": "000001", "name": "新龙头"},
    )

    assert list(bag) == ["000001", "000002", "000003", "000004"]
    assert bag["000001"]["priority"] == 1
    assert bag["000001"]["name"] == "新龙头"
    assert bag["000002"]["priority"] == 2
    assert bag["000003"]["priority"] == 3
    assert bag["000004"]["priority"] == 3
    ctx = bag["000001"]["theme_ctx"]
    assert ctx["leader_name"] == "新龙头"
    assert ctx["universe_tradeable"] == ["000001", "000002", "000003", "000004"]
    assert ctx["stock_names"] == {
                "000001": "新龙头", "000002": "中军",
            }
    assert "structure" not in ctx


def test_add_theme_full_pool_prefer_leader_keeps_old_leader_in_pool():
    bag = {}
    theme = {
        "label": "人工智能",
        "structure": {
            "leader": {"code": "000001", "name": "旧龙头"},
            "universe_tradeable": ["000001"],
        },
    }

    _add_theme_full_pool(
        bag,
        theme=theme,
        asof="2026-11-28",
        source="mainline",
        prio_leader=1,
        prio_core=2,
        prio_pool=3,
        prefer_leader={"code": "000009", "name": "新龙头"},
    )

    assert bag["000009"]["structure_role"] == "leader"
    assert bag["000009"]["name"] == "新龙头"
    assert bag["000001"]["structure_role"] == "core"
    assert bag["000001"]["name"] == "旧龙头"
    assert bag["000009"]["theme_ctx"]["universe_tradeable"] == ["000009", "000001"]


def test_theme_meta_normalizes_structure_and_fallbacks():
    structure = {
        "leader": {"code": "SH.600519", "name": "贵州茅台"},
        "core": [{"code": "000002"}, "000003", {"code": None}],
        "universe_tradeable": ["SH.600519", "000002", "bad"],
    }

    meta = _theme_meta({
        "label": "新进题材",
        "lifecycle_zh": "启动",
        "present_streak": 2,
        "score": 66,
        "one_day_tour": True,
        "structure": structure,
    })

    assert meta["theme_name"] == "新进题材"
    assert meta["theme_id"] == "新进题材"
    assert meta["lifecycle"] == "启动"
    assert meta["streak"] == 2
    assert meta["present_streak"] == 2
    assert meta["persist_score"] == 66
    assert meta["one_day_tour"] is True
    assert meta["leader_code"] == "600519"
    assert meta["core"] == ["000002", "000003"]
    assert meta["universe_tradeable"] == ["600519", "000002"]
    assert meta["structure"] == structure


def test_theme_meta_empty_defaults():
    meta = _theme_meta(None)

    assert meta["theme_name"] == ""
    assert meta["theme_id"] == ""
    assert meta["leader_code"] is None
    assert meta["core"] == []
    assert meta["universe_tradeable"] == []
    assert meta["structure"] == {}


def test_enrich_board_names_uses_persistence_without_overwriting():
    board = {
        "asof": "2026-11-28",
        "items": [
            {"symbol": "000001", "name": "已有名称"},
            {"symbol": "000002", "theme_ctx": {"source": "mainline"}},
            {"symbol": "600519"},
        ],
    }
    original_items = list(board["items"])
    persist = {
        "mainline": {"leader": {"code": "600519", "name": "贵州茅台"}},
        "themes": [
            {
                "structure": {
                    "leader": {"code": "000001", "name": "龙头名称"},
                    "core": [{"code": "000002", "name": "万科A"}],
                    "followers": [{"code": "000003", "name": "跟随名称"}],
                },
            },
        ],
    }

    enriched = enrich_board_names(board, persist=persist)

    assert enriched is not board
    assert board["items"] == original_items
    assert enriched["items"][0]["name"] == "已有名称"
    assert enriched["items"][1]["name"] == "万科A"
    assert enriched["items"][1]["theme_ctx"]["stock_name"] == "万科A"
    assert enriched["items"][1]["theme_ctx"]["source"] == "mainline"
    assert enriched["items"][2]["name"] == "贵州茅台"


def test_enrich_board_names_returns_original_when_no_change():
    named = {"items": [{"symbol": "000001", "name": "平安银行"}]}
    assert enrich_board_names(named) is named

    unnamed = {"items": [{"symbol": "000001"}]}
    assert enrich_board_names(unnamed, persist={}) is unnamed


def test_enrich_board_names_provider_failure_returns_original(monkeypatch):
    board = {"asof": "2026-11-28", "items": [{"symbol": "000001"}]}

    def failing_persistence(**_kwargs):
        raise RuntimeError("unavailable")

    monkeypatch.setattr(
        "deploy.theme_radar.get_theme_persistence", failing_persistence,
    )

    assert enrich_board_names(board) is board


def test_score_report_weights_and_bounds():
    payload = {
        "tracks": {
            "price": {"stance": "positive", "confidence": 0.8},
            "fundamentals": {"stance": "negative", "confidence": 0.6},
            "event": {"stance": "neutral", "confidence": 0.5},
            "macro": {"stance": "not_ready", "confidence": 0.0},
        },
        "tradeable": True,
        "size_mult": 0.4,
        "strategy_action": "enter",
        "eligibility": {"ok": True},
        "research_scale": {"combined_size_mult": 0.4},
    }
    theme_ctx = {
        "streak": 5,
        "persist_score": 60,
        "fund_score": 55,
        "one_day_tour": False,
    }
    scored = score_report(payload, theme_ctx=theme_ctx)
    assert 0 <= scored["composite"] <= 100
    dims = scored["dimensions"]
    assert dims["price"] > 50
    assert dims["fundamentals"] < 50
    assert dims["theme"] > 45
    assert dims["playbook"] > 40


def test_hitrate_sort_pins_streak3_then_blend():
    rows = [
        {
            "symbol": "low_streak_high_comp",
            "composite": 90,
            "tradeable": False,
            "structure_role": "leader",
            "dimensions": {"theme": 90, "playbook": 90},
            "theme_ctx": {"streak": 2},
        },
        {
            "symbol": "streak3_mid_blend",
            "composite": 70,
            "tradeable": False,
            "structure_role": "leader",
            "dimensions": {"theme": 60, "playbook": 60},
            "theme_ctx": {"streak": 3},
        },
        {
            "symbol": "streak4_high_blend",
            "composite": 65,
            "tradeable": False,
            "structure_role": "leader",
            "dimensions": {"theme": 80, "playbook": 80},
            "theme_ctx": {"streak": 4},
        },
    ]
    sort_board_rows(rows)
    # calib_v4：连续第3日优先于 ≥4
    assert [r["symbol"] for r in rows] == [
        "streak3_mid_blend",
        "streak4_high_blend",
        "low_streak_high_comp",
    ]
    assert rows[0]["hitrate_streak3_sweet"] is True
    assert rows[0]["hitrate_focus"] is True
    assert rows[2]["hitrate_focus"] is False


def test_layout_tradeable_first_over_high_blend():
    rows = [
        {
            "symbol": "watch_high",
            "composite": 80,
            "tradeable": False,
            "structure_role": "leader",
            "dimensions": {"theme": 90, "playbook": 90},
            "theme_ctx": {"streak": 4},
        },
        {
            "symbol": "trade_mid",
            "composite": 55,
            "tradeable": True,
            "structure_role": "core",
            "dimensions": {"theme": 50, "playbook": 50},
            "theme_ctx": {"streak": 2},
        },
    ]
    sort_board_rows(rows)
    assert rows[0]["symbol"] == "trade_mid"
    assert rows[0]["tradeable"] is True


def test_layout_theme_breaks_blend_tie():
    rows = [
        {
            "symbol": "low_theme",
            "composite": 60,
            "tradeable": True,
            "structure_role": "leader",
            "dimensions": {"theme": 40, "playbook": 60},
            "theme_ctx": {"streak": 3},
        },
        {
            "symbol": "high_theme",
            "composite": 60,
            "tradeable": True,
            "structure_role": "leader",
            "dimensions": {"theme": 55, "playbook": 45},
            "theme_ctx": {"streak": 3},
        },
    ]
    sort_board_rows(rows)
    assert rows[0]["symbol"] == "high_theme"


def test_build_universe_from_persist_fixture():
    persist = {
        "ok": True,
        "trade_date": "2026-11-28",
        "mainline": {
            "primary": {
                "label": "人工智能",
                "streak": 4,
                "persist_score": 70,
                "structure": {
                    "leader": {"code": "000001"},
                    "core": [{"code": "000002"}],
                    "universe_tradeable": ["000001", "000002"],
                },
            },
            "runner_up": {
                "label": "商业航天",
                "streak": 3,
                "structure": {
                    "leader": {"code": "300001"},
                    "core": [],
                    "universe_tradeable": ["300001"],
                },
            },
            "leader": {"code": "000001"},
            "universe_tradeable": ["000001", "000002"],
        },
        "themes": [
            {
                "label": "人工智能",
                "streak": 4,
                "persist_score": 70,
                "structure": {
                    "leader": {"code": "000001"},
                    "core": [{"code": "000002"}],
                    "universe_tradeable": ["000001", "000002"],
                },
            },
            {
                "label": "商业航天",
                "streak": 3,
                "structure": {
                    "leader": {"code": "300001"},
                    "core": [],
                    "universe_tradeable": ["300001"],
                },
            },
            {
                "label": "新进题材",
                "streak": 1,
                "structure": {
                    "leader": {"code": "600519", "name": "贵州茅台"},
                    "core": [{"code": "600520", "name": "三佳科技"}],
                    "universe_tradeable": ["600519", "600520", "600521"],
                },
            },
        ],
        "rotation_stage": {
            "ok": True,
            "days": [
                {
                    "date": "2026-11-28",
                    "top": ["人工智能", "新进题材"],
                    "enter": ["新进题材"],
                    "stay": ["人工智能"],
                    "exit": [],
                }
            ],
            "handoff": {
                "carry": ["人工智能"],
                "intrude": ["新进题材"],
            },
        },
    }
    uni = build_daily_universe(
        persist=persist, rotation=persist["rotation_stage"], limit=80
    )
    codes = [x["symbol"] for x in uni["items"]]
    assert "000001" in codes
    assert "000002" in codes
    assert "600519" in codes  # handoff enter leader
    assert "600520" in codes  # handoff enter core
    assert "600521" in codes  # handoff enter tradeable pool
    assert "300001" in codes  # runner-up
    assert uni["enter_labels"] == ["新进题材"]
    assert "人工智能" in uni["stay_labels"]
    persist["mainline"]["leader"] = {"code": "000001", "name": "平安银行"}
    persist["mainline"]["primary"]["structure"]["leader"]["name"] = "平安银行"
    persist["mainline"]["primary"]["structure"]["core"][0]["name"] = "万科A"
    uni2 = build_daily_universe(
        persist=persist, rotation=persist["rotation_stage"], limit=80
    )
    by2 = {x["symbol"]: x for x in uni2["items"]}
    assert by2["000001"]["name"] == "平安银行"
    assert by2["000002"]["name"] == "万科A"
    assert by2["600520"]["name"] == "三佳科技"


def test_universe_drops_exit_theme_even_if_streak():
    """今日退出题材即使 streak≥2 也不再入池。"""
    persist = {
        "ok": True,
        "trade_date": "2026-11-28",
        "mainline": {
            "primary": {
                "label": "人工智能",
                "structure": {
                    "leader": {"code": "000001", "name": "平安银行"},
                    "core": [],
                    "universe_tradeable": ["000001"],
                },
            },
            "runner_up": None,
            "universe_tradeable": ["000001"],
            "leader": {"code": "000001", "name": "平安银行"},
        },
        "themes": [
            {
                "label": "人工智能",
                "streak": 4,
                "structure": {
                    "leader": {"code": "000001", "name": "平安银行"},
                    "core": [],
                    "universe_tradeable": ["000001"],
                },
            },
            {
                "label": "退出版块",
                "streak": 5,
                "structure": {
                    "leader": {"code": "999999", "name": "退出票"},
                    "core": [{"code": "999998"}],
                    "universe_tradeable": ["999999", "999998"],
                },
            },
            {
                "label": "新进题材",
                "streak": 1,
                "structure": {
                    "leader": {"code": "600519", "name": "贵州茅台"},
                    "core": [],
                    "universe_tradeable": ["600519"],
                },
            },
        ],
        "rotation_stage": {
            "ok": True,
            "days": [
                {
                    "date": "2026-11-28",
                    "top": ["人工智能", "新进题材"],
                    "enter": ["新进题材"],
                    "stay": ["人工智能"],
                    "exit": ["退出版块"],
                }
            ],
            "handoff": {
                "carry": ["人工智能"],
                "intrude": ["新进题材"],
                "drop": ["退出版块"],
            },
        },
    }
    uni = build_daily_universe(
        persist=persist, rotation=persist["rotation_stage"], limit=80
    )
    codes = [x["symbol"] for x in uni["items"]]
    assert "999999" not in codes
    assert "999998" not in codes
    assert "600519" in codes
    assert uni["exit_labels"] == ["退出版块"]
    assert uni["enter_labels"] == ["新进题材"]


def test_build_universe_limit_and_source_counts():
    primary = {
        "label": "人工智能",
        "streak": 3,
        "structure": {
            "leader": {"code": "000001", "name": "平安银行"},
            "universe_tradeable": ["000001"],
        },
    }
    persistent = {
        "label": "持续题材",
        "streak": 2,
        "persist_score": 50,
        "structure": {
            "leader": {"code": "000002", "name": "持续龙头"},
            "universe_tradeable": ["000002"],
        },
    }
    persist = {
        "ok": True,
        "trade_date": "2026-11-28",
        "mainline": {
            "primary": primary,
            "leader": {"code": "000001", "name": "平安银行"},
            "universe_tradeable": ["000001"],
        },
        "themes": [primary, persistent],
    }

    limited = build_daily_universe(persist=persist, rotation={}, limit=1)
    unlimited = build_daily_universe(persist=persist, rotation={}, limit=0)

    assert limited["pool_n"] == 2
    assert limited["n"] == 1
    assert limited["limit"] == 1
    assert limited["items"][0]["symbol"] == "000001"
    assert limited["sources"]["mainline"] == 1
    assert unlimited["n"] == 2
    assert unlimited["sources"]["persist"] == 1


def test_load_daily_board_falls_back_to_latest(tmp_path):
    board = {
        "ok": True,
        "asof": "2026-11-27",
        "items": [{"symbol": "000001", "composite": 55}],
        "n": 1,
    }
    save_daily_board(board, store_dir=tmp_path)
    loaded = load_daily_board(store_dir=tmp_path)
    assert loaded is not None
    assert loaded["asof"] == "2026-11-27"
    assert loaded["n"] == 1
    # explicit missing asof should not fall back
    assert (
        load_daily_board("2099-01-01", store_dir=tmp_path, fallback_latest=False)
        is None
    )


def test_merge_theme_ctx_hydrates_from_daily_board(tmp_path):
    save_daily_board(
        {
            "ok": True,
            "asof": "2026-11-27",
            "items": [
                {
                    "symbol": "000811",
                    "name": "冰轮环境",
                    "theme_name": "通用设备",
                    "structure_role": "core",
                    "role_zh": "中军",
                    "source": "mainline",
                    "theme_ctx": {
                        "theme_name": "通用设备",
                        "lifecycle": "ferment",
                        "structure_role": "core",
                        "fund_pos_streak": 2,
                        "fund_score": 66,
                        "streak": 6,
                        "persist_score": 53.1,
                        "source": "mainline",
                    },
                }
            ],
            "n": 1,
        },
        store_dir=tmp_path,
    )
    merged = merge_theme_ctx(
        "000811",
        {"source": "api"},
        store_dir=tmp_path,
    )
    assert merged["theme_name"] == "通用设备"
    assert merged["lifecycle"] == "ferment"
    assert merged["structure_role"] == "core"
    assert merged["fund_pos_streak"] == 2
    assert merged["source"] == "mainline"


def test_theme_ctx_for_symbol_merges_fields_and_stock_names(tmp_path):
    save_daily_board(
        {
            "ok": True,
            "asof": "2026-11-27",
            "items": [
                {
                    "symbol": "000811",
                    "name": "冰轮环境",
                    "theme_name": "通用设备",
                    "structure_role": "core",
                    "role_zh": "中军",
                    "source": "mainline",
                    "theme_ctx": {
                        "source": "custom",
                        "fund_pos_streak": 2,
                        "stock_names": {"600000": "旧名称"},
                    },
                },
                {
                    "symbol": "000002",
                    "name": "万科A",
                    "theme_name": "通用设备",
                },
                {
                    "symbol": "600000",
                    "name": "其他名称",
                    "theme_name": "其他题材",
                },
            ],
        },
        store_dir=tmp_path,
    )

    ctx = theme_ctx_for_symbol("000811", store_dir=tmp_path)

    assert ctx["theme_name"] == "通用设备"
    assert ctx["structure_role"] == "core"
    assert ctx["role_zh"] == "中军"
    assert ctx["source"] == "custom"
    assert ctx["stock_name"] == "冰轮环境"
    assert ctx["leader_only"] is False
    assert ctx["stock_names"] == {
                "000811": "冰轮环境",
                "000002": "万科A",
                "600000": "其他名称",
            }


def test_theme_ctx_for_symbol_preserves_existing_and_handles_missing(tmp_path):
    save_daily_board(
        {
            "ok": True,
            "asof": "2026-11-27",
            "items": [
                {
                    "symbol": "000811",
                    "name": "板内名称",
                    "theme_name": "板内题材",
                    "structure_role": "core",
                    "role_zh": "板内角色",
                    "source": "mainline",
                    "theme_ctx": {
                        "theme_name": "已有题材",
                        "structure_role": "leader",
                        "role_zh": "已有角色",
                        "source": "custom",
                        "stock_name": "已有名称",
                        "leader_only": True,
                        "empty": "",
                    },
                },
            ],
        },
        store_dir=tmp_path,
    )

    ctx = theme_ctx_for_symbol("000811", store_dir=tmp_path)

    assert ctx["theme_name"] == "已有题材"
    assert ctx["structure_role"] == "leader"
    assert ctx["role_zh"] == "已有角色"
    assert ctx["source"] == "custom"
    assert ctx["stock_name"] == "已有名称"
    assert ctx["leader_only"] is True
    assert "empty" not in ctx
    assert theme_ctx_for_symbol("999999", store_dir=tmp_path) == {}
    assert theme_ctx_for_symbol("", store_dir=tmp_path) == {}
