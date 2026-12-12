"""L3 逐股涨跌幅取数降级链测试（FFD → akshare → push2，零网络）。

回归背景：上线时 L3 只依赖 FFD market_daily，未配 FFD_API_KEY 时
pct_map=0，concept_top 长期落成 48 字节空壳却无人报警。
"""
from __future__ import annotations

import datetime
import sys
import types

import pandas as pd

from home import update_sectors as u


def _empty_pct(**_):
    return {}


def _ffd_one_sample(**_):
    return {"600000.SH": {"pct": 1.0}}


def _fake_push2(*_, **__):
    return {
        "600000": {"f12": "600000", "f14": "浦发银行", "f2": 11.0, "f3": 3.5},
        "300750": {"f12": "300750", "f14": "宁德时代", "f2": 100.0, "f3": 8.0},
    }


def test_normalize_secucode_by_board():
    assert u._normalize_secucode("600000") == "600000.SH"
    assert u._normalize_secucode("900001") == "900001.SH"
    assert u._normalize_secucode("000001") == "000001.SZ"
    assert u._normalize_secucode("300750") == "300750.SZ"
    assert u._normalize_secucode("830799") == "830799.BJ"
    assert u._normalize_secucode("000001.SZ") == "000001.SZ"


def test_index_pct_row_writes_both_key_shapes():
    out: dict = {}
    u._index_pct_row(out, "600000", 1.5, 10.0, "浦发银行")
    assert "600000.SH" in out and "600000" in out
    assert out["600000.SH"]["name"] == "浦发银行"


def test_index_pct_row_skips_missing_pct():
    out: dict = {}
    u._index_pct_row(out, "600000", None, 10.0, "x")
    assert out == {}


def test_stock_pct_map_prefers_ffd(monkeypatch):
    def _boom():
        raise AssertionError("akshare 不应在 FFD 成功时被调用")

    monkeypatch.setattr(u, "_ffd_market_daily_pct", _ffd_one_sample)
    monkeypatch.setattr(u, "_stock_pct_map_akshare", _boom)
    mapping, source = u._stock_pct_map()
    assert source == "ffd"
    assert "600000.SH" in mapping


def test_stock_pct_map_falls_back_to_akshare(monkeypatch):
    monkeypatch.setattr(u, "_ffd_market_daily_pct", _empty_pct)
    payload = {"000001.SZ": {"pct": 2.0, "close": 9.0, "name": "平安银行"}}
    monkeypatch.setattr(u, "_stock_pct_map_akshare", lambda: payload)
    mapping, source = u._stock_pct_map()
    assert source == "akshare"
    assert mapping["000001.SZ"]["pct"] == 2.0


def test_stock_pct_map_falls_back_to_push2(monkeypatch):
    monkeypatch.setattr(u, "_ffd_market_daily_pct", _empty_pct)
    monkeypatch.setattr(u, "_stock_pct_map_akshare", dict)
    payload = {"600000.SH": {"pct": 0.5, "close": 10.0, "name": "x"}}
    monkeypatch.setattr(u, "_stock_pct_map_push2", lambda: payload)
    mapping, source = u._stock_pct_map()
    assert source == "push2"
    assert "600000.SH" in mapping


def test_stock_pct_map_all_sources_fail(monkeypatch):
    monkeypatch.setattr(u, "_ffd_market_daily_pct", _empty_pct)
    monkeypatch.setattr(u, "_stock_pct_map_akshare", dict)
    monkeypatch.setattr(u, "_stock_pct_map_push2", dict)
    mapping, source = u._stock_pct_map()
    assert mapping == {} and source is None


def test_run_l3_sorts_by_pct_and_fills_names():
    concept_list = [{
        "code": "BK1", "name": "AI", "pct": 5.0,
        "net_inflow": 1e8, "inflow_ratio": 3.0,
    }]
    board_stocks = {"BK1": {"600000.SH", "300750.SZ"}}
    pct_map = {
        "600000.SH": {"pct": 3.0, "close": 11.0, "name": "浦发银行"},
        "300750.SZ": {"pct": 8.0, "close": 100.0, "name": "宁德时代"},
    }
    out = u.run_l3(20, concept_list=concept_list,
                   board_stocks=board_stocks, pct_map=pct_map)
    assert len(out) == 1
    stocks = out[0]["stocks"]
    assert [s["code"] for s in stocks] == ["300750.SZ", "600000.SH"]
    assert stocks[0]["name"] == "宁德时代"


def test_run_l3_top20_cap():
    concept_list = [{"code": "BK1", "name": "AI", "pct": 5.0}]
    board_stocks = {"BK1": {f"60{i:04d}" for i in range(30)}}
    pct_map = {f"60{i:04d}": {"pct": float(i), "close": 10.0, "name": f"N{i}"}
               for i in range(30)}
    out = u.run_l3(20, concept_list=concept_list,
                   board_stocks=board_stocks, pct_map=pct_map)
    assert len(out[0]["stocks"]) == 20


def test_persist_l3_uses_fallback_chain(monkeypatch):
    saved: dict = {}
    monkeypatch.setattr(u, "_save", lambda name, obj: saved.__setitem__(name, obj))
    monkeypatch.setattr(u, "_em_fetch_board_constituents",
                        lambda: {"BK1": {"600000.SH"}})
    fallback = (
        {"600000.SH": {"pct": 3.0, "close": 11.0, "name": "浦发银行"}},
        "akshare",
    )
    monkeypatch.setattr(u, "_stock_pct_map", lambda **_: fallback)
    status = u._initial_status("20261109", datetime.datetime.now())
    status["trade_date"] = "2026-11-09"
    concept = [{"code": "BK1", "name": "AI", "pct": 5.0,
                "net_inflow": 1e8, "inflow_ratio": 3.0}]

    u._persist_l3_outputs(status, "20261109", concept, {}, {}, "20261109")

    assert status["l3_count"] == 1
    assert status["l3_pct_source"] == "akshare"
    items = saved["concept_top_20261109.json"]["items"]
    assert items[0]["stocks"][0]["name"] == "浦发银行"


def test_akshare_parser_maps_em_columns(monkeypatch):
    fake = types.ModuleType("akshare")
    fake.stock_zh_a_spot_em = lambda: pd.DataFrame({
        "代码": ["600000", "000001"],
        "名称": ["浦发银行", "平安银行"],
        "最新价": [11.0, 9.5],
        "涨跌幅": [3.5, -1.2],
    })
    monkeypatch.setitem(sys.modules, "akshare", fake)
    out = u._stock_pct_map_akshare()
    assert out["600000.SH"]["pct"] == 3.5
    assert out["600000.SH"]["name"] == "浦发银行"
    assert out["000001.SZ"]["pct"] == -1.2
    assert out["600000"]["pct"] == 3.5     # 裸 6 位键同样可命中


def test_akshare_parser_returns_empty_on_schema_change(monkeypatch):
    fake = types.ModuleType("akshare")
    fake.stock_zh_a_spot_em = lambda: pd.DataFrame({"unexpected": [1]})
    monkeypatch.setitem(sys.modules, "akshare", fake)
    assert u._stock_pct_map_akshare() == {}


def test_akshare_parser_survives_source_exception(monkeypatch):
    def _boom():
        raise RuntimeError("network down")

    fake = types.ModuleType("akshare")
    fake.stock_zh_a_spot_em = _boom
    monkeypatch.setitem(sys.modules, "akshare", fake)
    assert u._stock_pct_map_akshare() == {}


def test_push2_parser_maps_fields(monkeypatch):
    monkeypatch.setattr(u, "push2_boards", _fake_push2)
    out = u._stock_pct_map_push2()
    assert out["600000.SH"]["pct"] == 3.5
    assert out["300750.SZ"]["name"] == "宁德时代"
