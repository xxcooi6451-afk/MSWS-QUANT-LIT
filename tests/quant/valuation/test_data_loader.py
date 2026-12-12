"""Behavior tests for valuation input assembly."""
from __future__ import annotations

from pathlib import Path

from quant.valuation import data_loader


def test_load_valuation_inputs_preserves_arguments_and_derives_outputs(monkeypatch):
    rows = [
        {"报告期": "2023-12-31", "基本每股收益": 0.3},
        {"报告期": "2024-12-31", "基本每股收益": 0.4},
        {"报告期": "2025-12-31", "基本每股收益": 0.5},
        {"报告期": "2026-09-30", "基本每股收益": 9.9},
    ]
    calls = {"market": 0}

    def fake_market(_code6, *, as_of):
        calls["market"] += 1
        assert as_of == "2026-06-30"
        return {"close": 10.0, "name": "测试股份", "trade_date": "2026-06-30"}

    def fake_rows(code6, *, force_refresh, warnings):
        calls.update(code6=code6, force_refresh=force_refresh)
        warnings.append("财务警告")
        return rows, "test"

    monkeypatch.setattr(data_loader, "load_close_and_name", fake_market)
    monkeypatch.setattr(
        data_loader,
        "load_shares_maps",
        lambda: ({"600519": 0.008}, {"600519": 0.01}),
    )
    monkeypatch.setattr(data_loader, "_load_rows", fake_rows)
    monkeypatch.setattr(data_loader, "_cache_path", lambda _code6: Path("cache.json"))

    result = data_loader.load_valuation_inputs(
        "600519",
        force_refresh=True,
        data_cutoff_date="2026-06-30",
        cycle_years=2,
    )

    assert calls == {"market": 1, "code6": "600519", "force_refresh": True}
    assert result["shares"] == 100.0
    assert result["shares_wan"] == 0.01
    assert result["total_shares"] == 100.0
    assert result["float_shares"] == 80.0
    assert result["market_cap"] == 1_000.0
    assert result["market_cap_total"] == 1_000.0
    assert result["market_cap_float"] == 800.0
    assert result["shares_basis"] == "total"
    assert result["np_parent"] == 50.0
    assert result["np_adj"] is None
    assert result["history_n"] == 3
    assert result["history_total_n"] == 4
    assert [row["report_date"] for row in result["annual_history"]] == [
        "2024-12-31",
        "2025-12-31",
    ]
    assert result["cycle_mid_profit"] == 45.0
    assert any(w == "财务警告" for w in result["warnings"])
    assert any("DATA_MISSING:P2" in w for w in result["warnings"])
    assert any("PIT_INCOMPLETE" in w for w in result["warnings"])
    assert result["pit_status"] == "PIT_INCOMPLETE"


def test_load_valuation_inputs_falls_back_float_when_total_missing(monkeypatch):
    monkeypatch.setattr(
        data_loader,
        "load_close_and_name",
        lambda *_a, **_k: {"close": 10.0, "name": "X", "trade_date": "2026-01-01"},
    )
    monkeypatch.setattr(
        data_loader,
        "load_shares_maps",
        lambda: ({"000001": 1.0}, {}),
    )
    monkeypatch.setattr(
        data_loader,
        "_load_rows",
        lambda *_a, **_k: ([{"报告期": "2025-12-31", "基本每股收益": 1.0}], "test"),
    )
    monkeypatch.setattr(data_loader, "_cache_path", lambda _c: Path("c.json"))

    result = data_loader.load_valuation_inputs("000001", data_cutoff_date="2026-01-01")
    assert result["total_shares"] == 10000.0
    assert any("暂用流通股本" in w for w in result["warnings"])


def test_valuation_date_and_cutoff_are_separated(monkeypatch):
    seen = {}

    def fake_market(_code6, *, as_of):
        seen["as_of"] = as_of
        return {"close": 10.0, "name": "X", "trade_date": as_of}

    def fake_rows(code6, *, force_refresh, warnings):
        del code6, warnings
        seen["force_refresh"] = force_refresh
        return [{"报告期": "2024-12-31", "基本每股收益": 1.0}], "test"

    monkeypatch.setattr(data_loader, "load_close_and_name", fake_market)
    monkeypatch.setattr(data_loader, "load_shares_maps", lambda: ({}, {"600000": 1.0}))
    monkeypatch.setattr(data_loader, "_load_rows", fake_rows)
    monkeypatch.setattr(data_loader, "_cache_path", lambda _c: Path("c.json"))

    # patch PIT filter via core: cutoff should exclude 2025 if we add later — here just check as_of
    result = data_loader.load_valuation_inputs(
        "600000",
        valuation_date="2026-12-01",
        data_cutoff_date="2025-06-30",
        force_refresh=True,
    )
    assert seen["as_of"] == "2026-12-01"
    assert seen["force_refresh"] is True
    assert result["data_cutoff_date"] == "2025-06-30"
    assert any("日期分离" in w for w in result["warnings"])


def test_filter_rows_pit_drops_late_publish_and_marks_incomplete():
    rows = [
        {"报告期": "2024-12-31", "公告日期": "2025-03-01", "基本每股收益": 1.0},
        {"报告期": "2024-12-31", "公告日期": "2025-08-01", "基本每股收益": 2.0},
        {"报告期": "2023-12-31", "基本每股收益": 0.5},
    ]
    out, status = data_loader._filter_rows_pit(rows, "2025-06-30")
    pubs = [data_loader._publish_date(r) for r in out]
    assert "2025-08-01" not in pubs
    assert "2025-03-01" in pubs
    assert status == "PIT_INCOMPLETE"
    assert len(out) == 2


def test_provider_period_from_title():
    from quant.valuation.providers import _period_from_title

    assert _period_from_title("贵州茅台2024年年度报告") == "2024-12-31"
    assert _period_from_title("2024年半年度报告") == "2024-06-30"
    assert _period_from_title("2024年第三季度报告") == "2024-09-30"
    assert _period_from_title("无关公告") is None


def test_filter_rows_pit_ok_when_all_have_publish_date():
    rows = [
        {"报告期": "2024-12-31", "公告日期": "2025-03-01"},
        {"报告期": "2023-12-31", "披露日期": "2024-03-15"},
    ]
    out, status = data_loader._filter_rows_pit(rows, "2025-06-30")
    assert len(out) == 2
    assert status == "PIT_OK"


def test_enrich_publish_from_overlay(tmp_path, monkeypatch):
    overlay = tmp_path / "pub.yaml"
    overlay.write_text(
        "symbols:\n  '600519':\n    '2024-12-31': '2025-03-29'\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("VIBE_VALUATION_PUBLISH_OVERLAY", str(overlay))
    data_loader.clear_publish_overlay_cache()
    rows = [
        {"报告期": "2024-12-31", "基本每股收益": 1.0},
        {"报告期": "2023-12-31", "公告日期": "2024-03-01"},
    ]
    out, stats = data_loader.enrich_rows_with_publish_dates("600519", rows)
    assert data_loader._publish_date(out[0]) == "2025-03-29"
    assert out[0].get("_publish_source") == "overlay"
    assert stats["filled_overlay"] == 1
    assert data_loader._publish_date(out[1]) == "2024-03-01"
    assert stats["had_publish"] == 1
    # enrichment 后 PIT 可升为 OK
    filtered, status = data_loader._filter_rows_pit(out, "2025-06-30")
    assert status == "PIT_OK"
    assert len(filtered) == 2
    data_loader.clear_publish_overlay_cache()


def test_enrich_publish_from_period_cache(tmp_path, monkeypatch):
    cache_dir = tmp_path / "pubcache"
    cache_dir.mkdir()
    (cache_dir / "yjbb_20241231.json").write_text(
        '{"600519": "2025-03-28"}', encoding="utf-8"
    )
    monkeypatch.setenv("VIBE_VALUATION_PUBLISH_CACHE", str(cache_dir))
    monkeypatch.setenv("VIBE_VALUATION_PUBLISH_OVERLAY", str(tmp_path / "missing.yaml"))
    data_loader.clear_publish_overlay_cache()
    rows = [{"报告期": "2024-12-31", "基本每股收益": 1.0}]
    out, stats = data_loader.enrich_rows_with_publish_dates("600519", rows)
    assert data_loader._publish_date(out[0]) == "2025-03-28"
    assert stats["filled_period_cache"] == 1
    data_loader.clear_publish_overlay_cache()


def test_write_period_publish_map_merges(tmp_path, monkeypatch):
    cache_dir = tmp_path / "pubcache"
    monkeypatch.setenv("VIBE_VALUATION_PUBLISH_CACHE", str(cache_dir))
    path = data_loader.write_period_publish_map(
        "2024-12-31", {"600519": "2025-03-28", "000858": "2025-04-26"}
    )
    assert path.is_file()
    data_loader.write_period_publish_map("2024-12-31", {"600519": "2025-03-20"})
    got = data_loader._load_period_publish_map("2024-12-31")
    assert got["600519"] == "2025-03-20"
    assert got["000858"] == "2025-04-26"


def test_enrich_publish_from_remote_persists_symbol_cache(tmp_path, monkeypatch):
    cache_dir = tmp_path / "pubcache"
    cache_dir.mkdir()
    monkeypatch.setenv("VIBE_VALUATION_PUBLISH_CACHE", str(cache_dir))
    monkeypatch.setenv("VIBE_VALUATION_PUBLISH_OVERLAY", str(tmp_path / "missing.yaml"))
    data_loader.clear_publish_overlay_cache()

    def fake_cninfo(code6, **_kwargs):
        assert code6 == "600519"
        return {"2024-12-31": "2025-03-29", "2023-12-31": "2024-03-30"}

    monkeypatch.setattr(
        "quant.valuation.providers.fetch_publish_date_map_cninfo",
        fake_cninfo,
    )
    rows = [
        {"报告期": "2024-12-31", "基本每股收益": 1.0},
        {"报告期": "2023-12-31", "基本每股收益": 0.8},
    ]
    out, stats = data_loader.enrich_rows_with_publish_dates(
        "600519", rows, fetch_remote=True
    )
    assert stats["filled_remote"] == 2
    assert data_loader._publish_date(out[0]) == "2025-03-29"
    assert out[0].get("_publish_source") == "cninfo"
    # 远程结果已落盘；二次 enrich 不需远程
    out2, stats2 = data_loader.enrich_rows_with_publish_dates(
        "600519",
        [{"报告期": "2024-12-31"}],
        fetch_remote=False,
    )
    assert data_loader._publish_date(out2[0]) == "2025-03-29"
    assert stats2["filled_symbol_cache"] == 1
    assert stats2["filled_remote"] == 0
    data_loader.clear_publish_overlay_cache()


def test_enrich_does_not_invent_publish_date(tmp_path, monkeypatch):
    monkeypatch.setenv("VIBE_VALUATION_PUBLISH_CACHE", str(tmp_path / "empty_cache"))
    monkeypatch.setenv("VIBE_VALUATION_PUBLISH_OVERLAY", str(tmp_path / "missing.yaml"))
    data_loader.clear_publish_overlay_cache()
    rows = [{"报告期": "2024-12-31", "基本每股收益": 1.0}]
    out, stats = data_loader.enrich_rows_with_publish_dates(
        "600519", rows, fetch_remote=False
    )
    assert data_loader._publish_date(out[0]) == ""
    assert stats["still_missing"] == 1
    filtered, status = data_loader._filter_rows_pit(out, "2025-06-30")
    assert status == "PIT_INCOMPLETE"
    assert len(filtered) == 1  # report_date 代理仍可入池，但标 incomplete
    data_loader.clear_publish_overlay_cache()


def test_enrich_late_publish_dropped_by_pit(tmp_path, monkeypatch):
    """披露日晚于 cutoff 的年报在 enrich 后仍被 PIT 剔除。"""
    overlay = tmp_path / "pub.yaml"
    overlay.write_text(
        "symbols:\n  '600519':\n"
        "    '2024-12-31': '2025-08-15'\n"
        "    '2023-12-31': '2024-03-20'\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("VIBE_VALUATION_PUBLISH_OVERLAY", str(overlay))
    monkeypatch.setenv("VIBE_VALUATION_PUBLISH_CACHE", str(tmp_path / "pc"))
    data_loader.clear_publish_overlay_cache()
    rows = [
        {"报告期": "2024-12-31", "基本每股收益": 2.0},
        {"报告期": "2023-12-31", "基本每股收益": 1.0},
    ]
    enriched, stats = data_loader.enrich_rows_with_publish_dates("600519", rows)
    assert stats["filled_overlay"] == 2
    out, status = data_loader._filter_rows_pit(enriched, "2025-06-30")
    pubs = [data_loader._publish_date(r) for r in out]
    assert "2025-08-15" not in pubs
    assert "2024-03-20" in pubs
    assert status == "PIT_OK"
    assert len(out) == 1
    data_loader.clear_publish_overlay_cache()


def test_cache_stale_forces_hold(monkeypatch):
    monkeypatch.setattr(
        data_loader,
        "load_close_and_name",
        lambda *_a, **_k: {"close": 10.0, "name": "X", "trade_date": "2026-01-01"},
    )
    monkeypatch.setattr(
        data_loader, "load_shares_maps", lambda: ({}, {"600519": 1.0})
    )
    monkeypatch.setattr(
        data_loader,
        "_load_rows",
        lambda *_a, **_k: (
            [{"报告期": "2025-12-31", "基本每股收益": 1.0}],
            "cache_stale",
        ),
    )
    monkeypatch.setattr(data_loader, "_cache_path", lambda _c: Path("c.json"))

    result = data_loader.load_valuation_inputs(
        "600519", data_cutoff_date="2026-01-01"
    )
    assert result["status"] == "HOLD"
    assert "CACHE_STALE" in result["hard_stops"]
    assert any("过期缓存" in w for w in result["warnings"])
