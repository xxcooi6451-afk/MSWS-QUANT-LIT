"""P2 Task3：engine_version="portfolio" 全链接线契约测试（零网络）。

守护点：
  1. 返回 engine_version 标识 portfolio，且含组合净值序列；
  2. trades 带 security_id，两标的均有成交；
  3. 保留 data_source 血缘字段（P1 Task3 语义）；
  4. 缺 portfolio.codes → 取数前 fail-fast，不静默降级。
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "deploy"))

import quant.services.backtest_service as bs
from quant.exceptions import ConfigurationError


def _bars_closes(closes):
    return [{"date": f"2026-09-{10 + i:02d}", "open": c, "close": c,
             "high": c, "low": c, "volume": 10000}
            for i, c in enumerate(closes)]


_FAKE = {
    "sh600000": _bars_closes([10.0, 10.0, 11.0]),
    "sz000001": _bars_closes([20.0, 20.0, 22.0]),
    "sh000001": _bars_closes([3000.0, 3000.0, 3010.0]),
}


@pytest.fixture
def harness(tmp_path, monkeypatch):
    counts = {"fetch": 0}

    class _CoreStub:
        @staticmethod
        def norm_code(c):
            return (c or "").strip().lower()

        @staticmethod
        def tencent_klines(code, start, end):
            counts["fetch"] += 1
            return list(_FAKE.get(code, _FAKE["sh000001"]))

    monkeypatch.setattr(bs, "_core", _CoreStub())
    # P1-2：tencent 分支经 provider._core 取数——同步 patch core 模块属性
    import quant.data.provider as _prov
    monkeypatch.setattr(
        _prov._core, "tencent_klines", _CoreStub.tencent_klines)
    monkeypatch.setattr(bs, "RUNS_D", str(tmp_path / "runs"))
    monkeypatch.setattr(bs, "DB_PATH", str(tmp_path / "test.db"))
    monkeypatch.setattr(bs, "SETTINGS_P", tmp_path / "data" / "settings.json")

    class Harness:
        def run(self, cfg):
            return bs.BacktestService().run(cfg)

        counts_ = counts

    return Harness()


def _config(**extra):
    cfg = {
        "engine_version": "portfolio",
        "data_source": "tencent",
        "start": "2026-09-10",
        "end": "2026-09-12",
        "cash": 1_000_000,
        "fee": 0,          # 零费用/滑点：聚焦接线路由语义，
        "slippage": 0,     # 避免等权全额买入在组合现金约束下后单被作废
        # 接线契约聚焦路由语义；显式放宽 Round 1 默认风控，
        # 默认上限由 Round 1 契约单独覆盖。
        "max_order_value_pct": 1.0,
        "max_position_pct": 1.0,
        "portfolio": {"codes": ["sh600000", "sz000001"],
                      "mode": "equal_weight"},
    }
    cfg.update(extra)
    return cfg


def test_portfolio_chain_end_to_end(harness):
    rec = harness.run(_config())
    assert rec["engine_version"] == "portfolio"
    assert len(rec["nav"]) == 3            # 组合净值序列
    assert rec["data_source"] == "tencent"  # P1 血缘字段保留


def test_portfolio_trades_cover_both_sids(harness):
    rec = harness.run(_config())
    sids = {t["security_id"] for t in rec["trades"]}
    assert {"sh600000", "sz000001"} <= sids


def test_portfolio_missing_codes_fail_fast(harness):
    with pytest.raises(ConfigurationError):
        harness.run(_config(portfolio={"mode": "equal_weight"}))
    assert harness.counts_["fetch"] == 0   # 取数前已拒绝


def test_portfolio_record_has_no_factor_attribution_without_spec(harness):
    """等权目标路径不产生因子归属 → 记录里显式为 None（不凭空多字段）。"""
    rec = harness.run(_config())

    assert rec["factor_attribution"] is None


def _single_symbol_spec():
    from quant.backtest.strategies.spec import (
        EntrySpec,
        ExitSpec,
        StrategySpec,
    )

    entry = EntrySpec(
        name="fixed_entry",
        signals=lambda b, p: [1 if i == 0 else 0 for i in range(len(b))],
        private_exits=(ExitSpec(
            name="fixed_exit",
            signals=lambda b, p: [-1 if i == 1 else 0 for i in range(len(b))],
        ),),
    )
    return StrategySpec(name="spec-demo", style="trend", entries=(entry,),
                        cash=1_000_000.0)


def test_portfolio_record_includes_factor_attribution_with_spec(harness):
    """spec 装配路径 → 记录里带因子级已实现盈亏归因。"""
    rec = harness.run(_config(portfolio={"codes": ["sh600000"],
                                         "spec": _single_symbol_spec()}))

    attribution = rec["factor_attribution"]
    assert attribution is not None
    assert attribution["by_entry_factor"]["fixed_entry"]["trades"] >= 1
    assert attribution["by_exit_factor"]["fixed_exit"]["trades"] >= 1
    assert attribution["unmatched_qty"] == 0


def test_backtest_ui_has_factor_attribution_panel():
    """前端契约：回测结果页必须能展示因子级贡献。"""
    view = (ROOT / "deploy" / "frontend" / "views" / "app.html").read_text(
        encoding="utf-8")
    frontend = (ROOT / "deploy" / "frontend" / "js" / "backtest.js").read_text(
        encoding="utf-8")

    assert "bt-factor-attribution" in view
    assert "bt-factor-panel" in view
    assert "renderFactorAttribution" in frontend
    assert "factor_attribution" in frontend
    # 安全渲染：不得使用 innerHTML
    assert ".innerHTML" not in frontend


def test_ui_portfolio_payload_runs_end_to_end(harness):
    """UI 切到组合引擎后提交的请求体（含嵌套 cost 块）必须能跑通。"""
    body = {
        "engine_version": "portfolio",
        "data_source": "tencent",
        "start": "2026-09-10", "end": "2026-09-12",
        "cash": 1_000_000,
        "cost": {"fee": 0.03, "slippage": 0.1},
        "max_order_value_pct": 1.0, "max_position_pct": 1.0,
        "portfolio": {"codes": ["sh600000", "sz000001"],
                      "mode": "equal_weight"},
    }

    rec = harness.run(body)

    assert rec["engine_version"] == "portfolio"
    assert len(rec["nav"]) == 3
    sids = {t["security_id"] for t in rec["trades"]}
    assert {"sh600000", "sz000001"} <= sids


def test_backtest_ui_has_portfolio_engine_controls():
    """前端契约：必须能切引擎并配置组合标的 / 模式 / UMP 裁判。"""
    view = (ROOT / "deploy" / "frontend" / "views" / "app.html").read_text(
        encoding="utf-8")
    frontend = (ROOT / "deploy" / "frontend" / "js" / "backtest.js").read_text(
        encoding="utf-8")

    for control in ("bt-engine", "bt-portfolio-extra", "bt-codes",
                    "bt-portfolio-mode", "bt-ump"):
        assert control in view
    assert "syncBtEngine" in frontend
    assert "'/api/backtest/ump-models'" in frontend
    assert "engine_version:'portfolio'" in frontend


def test_portfolio_default_fee_no_insufficient_cash(harness):
    """默认非零 fee 路径：预留手续费后两标的均成交且无 insufficient_cash 作废。"""
    # 用默认 fee（不传 fee/slippage）——覆盖 I-1 真实路径
    rec2 = harness.run(
        {k: v for k, v in _config().items() if k not in ("fee", "slippage")})
    assert rec2["engine_version"] == "portfolio"
    sids = {t["security_id"] for t in rec2["trades"]}
    assert {"sh600000", "sz000001"} <= sids
    reasons = [c.get("reason", "") for c in rec2.get("cancelled", [])]
    assert not any("insufficient_cash" in r for r in reasons)


def test_portfolio_execution_timing_in_rec(harness):
    rec = harness.run(_config())
    assert rec["execution_timing"] == "next_open"


# ── alpha_screen 子模式（经 zoo.segmented_targets 接线 run_portfolio 分段口径）──

def _alpha_panel_closes(seed, n=70):
    rng = np.random.default_rng(seed)
    dates = [d.strftime("%Y-%m-%d")
             for d in pd.bdate_range("2026-01-01", periods=n)]
    out = []
    se = 0.0
    for _i in range(n):
        se += rng.normal(0.0005, 0.012)
        out.append(round(100.0 * np.exp(se), 2))
    return dates, out


class _AlphaStub:
    FAKE = {}

    @staticmethod
    def norm_code(c):
        return (c or "").strip().lower()

    @staticmethod
    def tencent_klines(code, start, end):
        return list(_AlphaStub.FAKE[code])


@pytest.fixture
def alpha_harness(tmp_path, monkeypatch):
    dates_dummy, closes_a = _alpha_panel_closes(seed=11)
    _, closes_b = _alpha_panel_closes(seed=22)
    _, closes_c = _alpha_panel_closes(seed=33)
    n = len(dates_dummy)
    bars_a, bars_b, bars_c = [], [], []
    prev = {0: 100.0, 1: 100.0, 2: 100.0}
    for i in range(n):
        rows = (bars_a, bars_b, bars_c)
        closes = (closes_a[i], closes_b[i], closes_c[i])
        for j, (lst, c) in enumerate(zip(rows, closes, strict=False)):
            o = prev[j]
            prev[j] = c
            lst.append({
                "date": dates_dummy[i], "open": o, "close": c,
                "high": max(o, c) * 1.001, "low": min(o, c) * 0.999,
                "volume": 1e6 + i * 1000.0})
    _AlphaStub.FAKE = {
        "sh600000": bars_a, "sz000001": bars_b, "sh600002": bars_c,
        "sh000001": bars_a,
    }
    monkeypatch.setattr(bs, "_core", _AlphaStub())
    # P1-2：tencent 分支经 provider._core 取数——同步 patch core 模块属性
    import quant.data.provider as _prov
    monkeypatch.setattr(
        _prov._core, "tencent_klines", _AlphaStub.tencent_klines)
    monkeypatch.setattr(bs, "RUNS_D", str(tmp_path / "runs"))
    monkeypatch.setattr(bs, "DB_PATH", str(tmp_path / "test.db"))
    monkeypatch.setattr(bs, "SETTINGS_P", tmp_path / "data" / "settings.json")

    class Harness:
        def run(self, cfg):
            return bs.BacktestService().run(cfg)

    return Harness()


def _alpha_config(**extra):
    cfg = {
        "engine_version": "portfolio",
        "data_source": "tencent",
        "start": "2026-01-01",
        "end": "2026-04-30",
        "cash": 1_000_000,
        "fee": 0,
        "slippage": 0,
        "max_order_value_pct": 1.0,
        "max_position_pct": 1.0,
        "portfolio": {
            "codes": ["sh600000", "sz000001", "sh600002"],
            "mode": "alpha_screen",
            "alpha_ids": ["alpha101_001"],
            "top_n": 2,
            "rebalance_every": 20,
        },
    }
    cfg.update(extra)
    return cfg


def test_alpha_screen_runs_through_portfolio_engine(alpha_harness):
    rec = alpha_harness.run(_alpha_config())
    assert rec["engine_version"] == "portfolio"
    assert rec["params"]["portfolio"]["mode"] == "alpha_screen"
    # 真实 alpha × 分段 rebalance：跨段至少触发一次换仓（卖出）。
    assert any(t["side"] == "sell" for t in rec["trades"])
    assert len(rec["nav"]) >= 60


def test_alpha_screen_requires_alpha_ids(alpha_harness):
    cfg = _alpha_config()
    del cfg["portfolio"]["alpha_ids"]
    with pytest.raises(ConfigurationError):
        alpha_harness.run(cfg)
