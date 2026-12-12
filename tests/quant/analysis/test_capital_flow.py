"""capital_flow 纯函数单测（无网络）。"""
from __future__ import annotations

from pathlib import Path

from quant.analysis.capital_flow import (
    _parse_szse_dqgm,
    aggregate_by_category,
    build_etf_flows_from_shares,
    build_snapshot,
    estimate_net_creation_with_nav_prev,
    slice_by_window,
    synthesize_hsgt,
    universe_code_index,
    yuan_to_yi,
)


def test_parse_szse_dqgm_html():
    assert _parse_szse_dqgm("<a href='x'>1,234.56</a>") == 1234.56
    assert _parse_szse_dqgm("100") == 100.0


def test_backfill_etf_share_history_mocked(tmp_path: Path, monkeypatch):
    from quant.analysis import capital_flow as cf

    store = tmp_path / "cf"
    store.mkdir()
    # 最小宇宙：一只沪市
    uni = {
        "categories": [
            {
                "id": "semi",
                "name": "半导体",
                "kind": "industry",
                "codes": [{"code": "512480", "name": "半导体ETF", "exchange": "SH"}],
            }
        ]
    }
    up = tmp_path / "uni.json"
    up.write_text(__import__("json").dumps(uni), encoding="utf-8")

    def fake_sse(codes, asof):
        if asof in ("2026-01-02", "2026-01-05", "2026-01-06"):
            return {"512480": 1.0e8 + (hash(asof) % 7) * 1e6}, []
        return {}, [f"empty:{asof}"]

    def fake_szse(codes):
        return {}, [], ""

    def fake_nav(code, start, end, *, exchange=""):
        return {
            "2026-01-02": 1.0,
            "2026-01-05": 1.0,
            "2026-01-06": 1.0,
        }

    monkeypatch.setattr(cf, "_fetch_scale_sse_direct", fake_sse)
    monkeypatch.setattr(cf, "_fetch_scale_szse_direct", fake_szse)
    monkeypatch.setattr(cf, "_fetch_nav_hist", fake_nav)
    monkeypatch.setattr(cf, "time", type("T", (), {"sleep": staticmethod(lambda *_: None)})())

    snap = cf.backfill_etf_share_history(
        store_dir=store,
        universe_path=up,
        asof="2026-01-06",
        days=10,
        sleep_s=0,
    )
    assert snap["ok"] is True
    assert snap["backfill"]["sse_ok_n"] >= 2
    assert (snap.get("etf") or {}).get("series_industry") or (snap.get("etf") or {}).get("table_industry")
    etf = __import__("json").loads((store / "etf_daily.json").read_text(encoding="utf-8"))
    assert len(etf["by_code"]["512480"]) >= 2
    assert any(r.get("net_creation_yi") is not None for r in etf["by_code"]["512480"])


def test_net_creation_basic():
    # +1e8 份 × 1.2 元 = 1.2e8 元 = 1.2 亿
    yuan = estimate_net_creation_with_nav_prev(2e8, 1e8, 1.2, 1.2)
    assert yuan == 1.2e8
    assert yuan_to_yi(yuan) == 1.2


def test_split_guard_zeros_flow():
    # 份额翻倍(+100%) 且净值腰斩 → 折算，置 0
    yuan = estimate_net_creation_with_nav_prev(2e8, 1e8, 0.5, 1.0)
    assert yuan == 0.0


def test_slice_by_window_1y():
    rows = [{"date": f"d{i:04d}", "net_yi": float(i)} for i in range(300)]
    out = slice_by_window(rows, "1y")
    assert len(out) == 252
    assert out[0]["date"] == "d0048"
    assert out[-1]["date"] == "d0299"


def test_build_etf_flows_and_category(tmp_path: Path):
    hist = [
        {"date": "2026-01-01", "shares": 1e8, "nav": 1.0},
        {"date": "2026-01-02", "shares": 1.1e8, "nav": 1.0},
        {"date": "2026-01-03", "shares": 1.0e8, "nav": 1.0},
    ]
    flows = build_etf_flows_from_shares(hist)
    assert flows[0]["net_creation_yi"] is None
    assert flows[1]["net_creation_yi"] == 0.1  # +0.1亿份 * 1 = 0.1亿
    assert flows[2]["net_creation_yi"] == -0.1

    code_index = {
        "510300": {
            "category_id": "hs300",
            "category_name": "沪深300",
            "kind": "broad",
        },
        "159919": {
            "category_id": "hs300",
            "category_name": "沪深300",
            "kind": "broad",
        },
    }
    series = {
        "510300": flows,
        "159919": [
            {"date": "2026-01-02", "net_creation_yi": 0.05},
            {"date": "2026-01-03", "net_creation_yi": -0.02},
        ],
    }
    cats = aggregate_by_category(series, code_index)
    assert "hs300" in cats
    by_d = {p["date"]: p["net_yi"] for p in cats["hs300"]}
    assert by_d["2026-01-02"] == 0.15
    assert by_d["2026-01-03"] == -0.12


def test_synthesize_hsgt_north_south():
    parts = {
        "沪股通": [
            {"date": "2026-01-01", "net_yi": 10.0},
            {"date": "2026-01-02", "net_yi": -3.0},
        ],
        "深股通": [
            {"date": "2026-01-01", "net_yi": 5.0},
            {"date": "2026-01-02", "net_yi": 1.0},
        ],
        "港股通沪": [{"date": "2026-01-01", "net_yi": 2.0}],
        "港股通深": [{"date": "2026-01-01", "net_yi": 3.0}],
    }
    out = synthesize_hsgt(parts)
    north = {p["date"]: p["net_yi"] for p in out["north"]}
    assert north["2026-01-01"] == 15.0
    assert north["2026-01-02"] == -2.0
    south = {p["date"]: p["net_yi"] for p in out["south"]}
    assert south["2026-01-01"] == 5.0


def test_universe_loads():
    idx = universe_code_index()
    assert "510300" in idx
    assert idx["510300"]["category_id"] == "hs300"
    assert "159915" in idx
    assert "512480" in idx
    assert idx["512480"]["kind"] == "industry"


def test_build_snapshot_from_store(tmp_path: Path):
    store = tmp_path / "capital_flow"
    store.mkdir()
    etf = {
        "version": "capital_flow_v1",
        "asof": "2026-01-03",
        "source_gap": [],
        "by_code": {
            "510300": build_etf_flows_from_shares(
                [
                    {"date": "2026-01-01", "shares": 1e8, "nav": 1.0, "name": "沪深300ETF", "main_force_yi": 0.1},
                    {"date": "2026-01-02", "shares": 1.2e8, "nav": 1.0, "name": "沪深300ETF", "main_force_yi": -0.2},
                    {"date": "2026-01-03", "shares": 1.1e8, "nav": 1.0, "name": "沪深300ETF", "main_force_yi": 0.0},
                ]
            ),
            "512480": build_etf_flows_from_shares(
                [
                    {"date": "2026-01-01", "shares": 1e8, "nav": 1.0, "name": "半导体ETF"},
                    {"date": "2026-01-02", "shares": 1.5e8, "nav": 1.0, "name": "半导体ETF"},
                    {"date": "2026-01-03", "shares": 1.4e8, "nav": 1.0, "name": "半导体ETF"},
                ]
            ),
        },
    }
    (store / "etf_daily.json").write_text(
        __import__("json").dumps(etf, ensure_ascii=False), encoding="utf-8"
    )
    hsgt = synthesize_hsgt(
        {
            "沪股通": [{"date": "2026-01-02", "net_yi": 1.0}, {"date": "2026-01-03", "net_yi": 2.0}],
            "深股通": [{"date": "2026-01-02", "net_yi": 1.0}, {"date": "2026-01-03", "net_yi": 3.0}],
            "港股通沪": [{"date": "2026-01-03", "net_yi": 0.5}],
            "港股通深": [{"date": "2026-01-03", "net_yi": 0.5}],
        }
    )
    (store / "hsgt_daily.json").write_text(
        __import__("json").dumps(hsgt, ensure_ascii=False), encoding="utf-8"
    )
    snap = build_snapshot(store_dir=store, window="1y")
    assert snap["ok"] is True
    assert snap["kpi"]["north"]["today"] == 5.0
    assert snap["kpi"]["south"]["today"] == 1.0
    assert snap["etf"]["table"]
    assert all(r.get("kind") != "industry" for r in snap["etf"]["table"])
    assert any(r.get("code") == "512480" for r in snap["etf"]["table_industry"])
    # 宽基 1.1e8-1.2e8 = -0.1；行业 1.4-1.5 = -0.1 → KPI today 分开
    assert snap["kpi"]["etf_creation"]["today"] == -0.1
    assert snap["kpi"]["etf_industry"]["today"] == -0.1
    assert snap["etf"]["series_industry"]
    assert snap["intent_flag"] == "NOT_REAL_INTENT"


def test_persist_etf_day_writes_daily_and_merges(tmp_path: Path, monkeypatch):
    from quant.analysis import capital_flow as cf

    store = tmp_path / "cf"
    store.mkdir()
    uni = {
        "categories": [
            {
                "id": "ai",
                "name": "人工智能",
                "kind": "industry",
                "codes": [
                    {"code": "159819", "name": "人工智能ETF", "exchange": "SZ"},
                    {"code": "512480", "name": "半导体ETF", "exchange": "SH"},
                ],
            }
        ]
    }
    up = tmp_path / "uni.json"
    up.write_text(__import__("json").dumps(uni), encoding="utf-8")

    monkeypatch.setattr(
        cf,
        "_fetch_etf_spot",
        lambda codes: (
            {
                "159819": {"name": "人工智能ETF", "nav": 1.2, "shares": None},
                "512480": {"name": "半导体ETF", "nav": 0.9, "shares": None},
            },
            [],
        ),
    )
    monkeypatch.setattr(
        cf, "_fetch_scale_sse", lambda codes, asof: ({"512480": 2.0e8}, [])
    )
    monkeypatch.setattr(
        cf, "_fetch_scale_szse", lambda codes: ({"159819": 1.5e8}, [])
    )
    monkeypatch.setattr(cf, "_fetch_nav_hist", lambda *a, **k: {})
    monkeypatch.setattr(cf, "time", type("T", (), {"sleep": staticmethod(lambda *_: None)})())

    out = cf.persist_etf_day(
        store_dir=store,
        universe_path=up,
        asof="2026-12-09",
        force=True,
        fetch_nav=False,
        sleep_s=0,
    )
    assert out["ok"] is True
    assert out["shares_n"] == 2
    day_fp = cf.etf_day_path("2026-12-09", store)
    assert day_fp.is_file()
    day = __import__("json").loads(day_fp.read_text(encoding="utf-8"))
    by_code = {r["code"]: r for r in day["items"]}
    assert by_code["159819"]["shares"] == 1.5e8
    assert by_code["512480"]["shares"] == 2.0e8

    etf = __import__("json").loads((store / "etf_daily.json").read_text(encoding="utf-8"))
    assert "159819" in etf["by_code"]
    assert etf["by_code"]["159819"][-1]["shares"] == 1.5e8

    skip = cf.persist_etf_day(
        store_dir=store,
        universe_path=up,
        asof="2026-12-09",
        force=False,
        fetch_nav=False,
        sleep_s=0,
    )
    assert skip["skipped"] is True
