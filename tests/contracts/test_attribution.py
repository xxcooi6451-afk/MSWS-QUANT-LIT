"""W3.4 Brinson-Fachler 业绩归因单元测试 + 引擎集成测试。

覆盖：
  1. AttributionFactor / DailyAttribution / AttributionResult dataclass
  2. AttributionEngine.compute_brinson 数学正确性
  3. _normalize_weights 边界
  4. 行业汇总 + 信息比率 + 跟踪误差
  5. 单日 compute_daily
  6. holdings_to_weights 辅助
  7. BacktestService.compute_attribution 集成（不修改原始 record）
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from quant.backtest.attribution import (
    AttributionEngine,
    AttributionFactor,
    _normalize_weights,
    holdings_to_weights,
)

# ─────────────────── _normalize_weights ───────────────────

class TestNormalizeWeights:

    def test_basic(self):
        w = _normalize_weights({"A": 0.5, "B": 0.5})
        assert w == {"A": 0.5, "B": 0.5}

    def test_auto_normalize(self):
        """非 1.0 总和 → 自动归一化。"""
        w = _normalize_weights({"A": 2, "B": 2})
        assert abs(sum(w.values()) - 1.0) < 1e-9

    def test_negative_clip(self):
        """负权重 → 0。"""
        w = _normalize_weights({"A": 0.5, "B": -0.1})
        assert w["B"] == 0.0

    def test_all_zero(self):
        w = _normalize_weights({})
        assert w == {}

    def test_within_tolerance(self):
        """误差在 1e-3 内 → 不重归一。"""
        w = _normalize_weights({"A": 0.5, "B": 0.5001})
        assert w == {"A": 0.5, "B": 0.5001}


# ─────────────────── Brinson 数学正确性 ───────────────────

class TestBrinsonMath:

    def test_perfect_match_zero_active(self):
        """组合 = 基准 → 所有因子 = 0。"""
        wp = wb = {"TECH": 0.5, "FIN": 0.5}
        rp = rb = {"TECH": 0.02, "FIN": 0.01}
        result = AttributionEngine.compute_brinson(
            {"2024-01-02": wp}, {"2024-01-02": wb},
            {"2024-01-02": rp}, {"2024-01-02": rb},
        )
        d = result.per_day[0]
        assert abs(d.allocation) < 1e-9
        assert abs(d.selection) < 1e-9
        assert abs(d.interaction) < 1e-9
        assert abs(d.active_return) < 1e-9

    def test_allocation_only(self):
        """权重偏差，无选股差异 → 仅 allocation。"""
        wp = {"TECH": 0.7, "FIN": 0.3}
        wb = {"TECH": 0.5, "FIN": 0.5}
        rp = rb = {"TECH": 0.02, "FIN": 0.01}
        result = AttributionEngine.compute_brinson(
            {"2024-01-02": wp}, {"2024-01-02": wb},
            {"2024-01-02": rp}, {"2024-01-02": rb},
        )
        d = result.per_day[0]
        # 基准总收益 = 0.5*0.02 + 0.5*0.01 = 0.015
        # alloc_TECH = (0.7-0.5) * (0.02 - 0.015) = 0.2 * 0.005 = 0.001
        # alloc_FIN  = (0.3-0.5) * (0.01 - 0.015) = -0.2 * -0.005 = 0.001
        # total alloc = 0.002
        assert abs(d.allocation - 0.002) < 1e-9, f"got {d.allocation}"
        assert abs(d.selection) < 1e-9
        assert abs(d.interaction) < 1e-9

    def test_selection_only(self):
        """权重相同，选股差异 → 仅 selection。"""
        wp = wb = {"TECH": 0.5, "FIN": 0.5}
        rp = {"TECH": 0.04, "FIN": 0.01}  # TECH 选股更优
        rb = {"TECH": 0.02, "FIN": 0.01}
        result = AttributionEngine.compute_brinson(
            {"2024-01-02": wp}, {"2024-01-02": wb},
            {"2024-01-02": rp}, {"2024-01-02": rb},
        )
        d = result.per_day[0]
        # sel_TECH = 0.5 * (0.04 - 0.02) = 0.01
        # sel_FIN  = 0.5 * (0.01 - 0.01) = 0
        # total sel = 0.01
        assert abs(d.selection - 0.01) < 1e-9, f"got {d.selection}"
        assert abs(d.allocation) < 1e-9

    def test_interaction_only(self):
        """权重与选股均有差异 → interaction 不为零。"""
        wp = {"TECH": 0.7, "FIN": 0.3}
        wb = {"TECH": 0.5, "FIN": 0.5}
        rp = {"TECH": 0.04, "FIN": 0.01}
        rb = {"TECH": 0.02, "FIN": 0.01}
        result = AttributionEngine.compute_brinson(
            {"2024-01-02": wp}, {"2024-01-02": wb},
            {"2024-01-02": rp}, {"2024-01-02": rb},
        )
        d = result.per_day[0]
        # 三者应非零
        assert d.allocation != 0
        assert d.selection != 0
        assert d.interaction != 0

    def test_active_decomposition(self):
        """Active = Allocation + Selection + Interaction（数学恒等）。"""
        wp = {"TECH": 0.6, "FIN": 0.3, "HEALTH": 0.1}
        wb = {"TECH": 0.4, "FIN": 0.4, "HEALTH": 0.2}
        rp = {"TECH": 0.05, "FIN": -0.01, "HEALTH": 0.03}
        rb = {"TECH": 0.02, "FIN": 0.01, "HEALTH": 0.025}
        result = AttributionEngine.compute_brinson(
            {"2024-01-02": wp}, {"2024-01-02": wb},
            {"2024-01-02": rp}, {"2024-01-02": rb},
        )
        d = result.per_day[0]
        expected = d.allocation + d.selection + d.interaction
        assert abs(d.active_return - expected) < 1e-9

    def test_multi_day_cumulative(self):
        """多日累计 = 单日累加。"""
        wp = {"TECH": 0.6, "FIN": 0.4}
        wb = {"TECH": 0.5, "FIN": 0.5}
        days = ["2024-01-02", "2024-01-03", "2024-01-04"]
        rp_map = {
            days[0]: {"TECH": 0.02, "FIN": 0.01},
            days[1]: {"TECH": -0.01, "FIN": 0.03},
            days[2]: {"TECH": 0.04, "FIN": 0.02},
        }
        rb_map = {
            days[0]: {"TECH": 0.01, "FIN": 0.01},
            days[1]: {"TECH": 0.00, "FIN": 0.02},
            days[2]: {"TECH": 0.03, "FIN": 0.01},
        }
        result = AttributionEngine.compute_brinson(
            dict.fromkeys(days, wp), dict.fromkeys(days, wb),
            rp_map, rb_map,
        )
        assert len(result.per_day) == 3
        # 累计 = 三个因子累加
        manual_alloc = sum(d.allocation for d in result.per_day)
        manual_sel = sum(d.selection for d in result.per_day)
        manual_int = sum(d.interaction for d in result.per_day)
        assert abs(result.cumulative_allocation - manual_alloc) < 1e-9
        assert abs(result.cumulative_selection - manual_sel) < 1e-9
        assert abs(result.cumulative_interaction - manual_int) < 1e-9

    def test_sector_summary(self):
        """行业累计汇总正确。"""
        wp = {"TECH": 0.6, "FIN": 0.4}
        wb = {"TECH": 0.5, "FIN": 0.5}
        days = ["2024-01-02", "2024-01-03"]
        rp_map = {d: {"TECH": 0.04, "FIN": 0.01} for d in days}
        rb_map = {d: {"TECH": 0.02, "FIN": 0.01} for d in days}
        result = AttributionEngine.compute_brinson(
            dict.fromkeys(days, wp), dict.fromkeys(days, wb),
            rp_map, rb_map,
        )
        assert "TECH" in result.sector_summary
        assert "FIN" in result.sector_summary
        # TECH 的 avg_weight = 0.6
        assert abs(result.sector_summary["TECH"]["weight_avg"] - 0.6) < 1e-9
        assert result.sector_summary["TECH"]["days"] == 2

    def test_empty_dates(self):
        result = AttributionEngine.compute_brinson({}, {}, {}, {})
        assert result.per_day == ()
        assert result.cumulative_active == 0

    def test_misaligned_dates(self):
        """日期不对齐 → 只取交集。"""
        result = AttributionEngine.compute_brinson(
            {"2024-01-02": {"A": 1.0}},
            {"2024-01-02": {"A": 1.0}, "2024-01-03": {"A": 1.0}},
            {"2024-01-02": {"A": 0.01}},
            {"2024-01-02": {"A": 0.01}},
        )
        assert len(result.per_day) == 1


class TestInfoRatio:

    def test_zero_active_series(self):
        """无交易日 → IR = 0。"""
        result = AttributionEngine.compute_brinson({}, {}, {}, {})
        assert result.info_ratio == 0
        assert result.tracking_error == 0

    def test_high_info_ratio(self):
        """持续正 active + 波动 → 高 IR。"""
        wp = {"TECH": 0.7, "FIN": 0.3}
        wb = {"TECH": 0.5, "FIN": 0.5}
        days = [f"2024-01-{i+2:02d}" for i in range(20)]
        # 用 sin 波动让每日 active_return 有差异
        rp_map = {}
        rb_map = {}
        for i, d in enumerate(days):
            jitter = 0.005 * math.sin(i * 0.7)
            rp_map[d] = {"TECH": 0.03 + jitter, "FIN": 0.01 + jitter * 0.5}
            rb_map[d] = {"TECH": 0.01, "FIN": 0.01}
        result = AttributionEngine.compute_brinson(
            dict.fromkeys(days, wp), dict.fromkeys(days, wb),
            rp_map, rb_map,
        )
        # IR 应 > 0（持续正 active）
        assert result.info_ratio > 0
        # 跟踪误差应 > 0（每日 active 有波动）
        assert result.tracking_error > 0


# ─────────────────── compute_daily 单日 ───────────────────

class TestDailyHelper:

    def test_aggregate_match(self):
        wp = {"TECH": 0.6, "FIN": 0.4}
        wb = {"TECH": 0.5, "FIN": 0.5}
        rp = {"TECH": 0.04, "FIN": 0.01}
        rb = {"TECH": 0.02, "FIN": 0.01}
        f = AttributionEngine.compute_daily(wp, wb, rp, rb)
        assert f.sector == "__ALL__"
        # 与 multi-day 单日调用结果一致
        result = AttributionEngine.compute_brinson(
            {"2024-01-02": wp}, {"2024-01-02": wb},
            {"2024-01-02": rp}, {"2024-01-02": rb},
        )
        d = result.per_day[0]
        assert abs(f.allocation - d.allocation) < 1e-9
        assert abs(f.selection - d.selection) < 1e-9
        assert abs(f.interaction - d.interaction) < 1e-9


# ─────────────────── holdings_to_weights ───────────────────

class TestHoldingsToWeights:

    def test_basic(self):
        holdings = [{"code": "600000", "shares": 100, "price": 10.0},
                    {"code": "600036", "shares": 50, "price": 20.0}]
        sector_map = {"600000": "FIN", "600036": "TECH"}
        # 总市值 = 100*10 + 50*20 = 2000
        weights = holdings_to_weights(holdings, total_value=2000, sector_map=sector_map)
        assert abs(weights["FIN"] - 1000 / 2000) < 1e-9
        assert abs(weights["TECH"] - 1000 / 2000) < 1e-9

    def test_unknown_sector(self):
        holdings = [{"code": "999999", "shares": 100, "price": 10.0}]
        weights = holdings_to_weights(holdings, 1000, sector_map={})
        assert "UNKNOWN" in weights

    def test_empty(self):
        weights = holdings_to_weights([], 1000, {})
        assert weights == {"CASH": 1.0}

    def test_zero_total(self):
        weights = holdings_to_weights([{"code": "A", "shares": 1, "price": 1}], 0, {})
        assert weights == {"CASH": 1.0}


# ─────────────────── AtttributionFactor 属性 ───────────────────

class TestAttributionFactor:

    def test_active_property(self):
        f = AttributionFactor(
            sector="X", weight_portfolio=0.5, weight_benchmark=0.4,
            return_portfolio=0.02, return_benchmark=0.015,
            return_benchmark_total=0.013,
            allocation=0.001, selection=0.002, interaction=0.0005,
        )
        assert abs(f.active - 0.0035) < 1e-9


# ─────────────────── AttributionResult.to_dict ───────────────────

class TestResultSerialization:

    def test_to_dict_keys(self):
        wp = wb = {"A": 1.0}
        rp = rb = {"A": 0.01}
        result = AttributionEngine.compute_brinson(
            {"2024-01-02": wp}, {"2024-01-02": wb},
            {"2024-01-02": rp}, {"2024-01-02": rb},
        )
        d = result.to_dict()
        assert "cumulative" in d
        assert "info_ratio" in d
        assert "tracking_error" in d
        assert "sector_summary" in d
        assert "per_day" in d
        assert d["cumulative"]["active"] == 0


# ─────────────────── BacktestService.compute_attribution 集成 ───────────────────

class TestServiceIntegration:

    def _make_run_file(self, tmpdir):
        """构造一个 mock run JSON 文件。"""
        nav = []
        v = 100000.0
        for i in range(20):
            v *= 1.005
            nav.append({"date": f"2023-01-{i+1:02d}", "value": round(v, 2)})
        trades = [
            {"date": "2023-01-05", "side": "buy", "code": "600000",
             "shares": 1000, "price": 10.0, "fee": 3.0},
            {"date": "2023-01-15", "side": "sell", "code": "600000",
             "shares": 1000, "price": 11.0, "fee": 3.3},
        ]
        rec = {
            "id": "test_run_001",
            "symbol": "600000",
            "nav": nav,
            "trades": trades,
        }
        path = Path(tmpdir) / "test_run_001.json"
        with open(path, "w", encoding="utf-8") as f:
            json.dump(rec, f)
        return str(path)

    def test_compute_attribution_basic(self, tmp_path, monkeypatch):
        from quant.services.backtest_service import RUNS_D, BacktestService
        rec_path = self._make_run_file(tmp_path)
        target = RUNS_D / "test_run_001.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(Path(rec_path).read_text(encoding="utf-8"),
                           encoding="utf-8")

        svc = BacktestService()
        result = svc.compute_attribution("test_run_001")
        assert result["run_id"] == "test_run_001"
        assert "attribution" in result
        assert "cumulative" in result["attribution"]
        # 单标的策略：active 应非零（因为有买入持仓）
        attr = result["attribution"]
        assert attr["cumulative"]["portfolio_return"] != 0
        assert attr["per_day"]
        assert attr["sector_summary"]
        target.unlink()

    def test_compute_attribution_missing_run(self):
        from quant.services.backtest_service import BacktestService
        svc = BacktestService()
        with pytest.raises(FileNotFoundError):
            svc.compute_attribution("nonexistent_run_id")

    def test_attribution_api_rebuilds_without_sector_weights(self, tmp_path):
        """HTTP 入口 attribution()：无 sector_weights 时仍能从 nav/trades 出数。"""
        from quant.backtest.attribution import attribution

        nav = [{"date": f"2023-01-{i+1:02d}", "value": 100000 * (1.01 ** i)}
               for i in range(10)]
        bench = [{"date": f"2023-01-{i+1:02d}", "value": 100000 * (1.005 ** i)}
                 for i in range(10)]
        rec = {
            "id": "attr_rebuild_001",
            "symbol": "sh600519",
            "nav": nav,
            "bench": bench,
            "trades": [
                {"date": "2023-01-03", "side": "buy", "code": "sh600519",
                 "shares": 100, "price": 100.0, "fee": 1.0},
            ],
        }
        path = Path(tmp_path) / "attr_rebuild_001.json"
        path.write_text(json.dumps(rec), encoding="utf-8")
        out = attribution(str(tmp_path), "attr_rebuild_001")
        assert out["id"] == "attr_rebuild_001"
        attr = out["attribution"]
        assert attr["per_day"]
        assert "sh600519" in attr["sector_summary"] or "CASH" in attr["sector_summary"]
        assert attr["cumulative"]["portfolio_return"] != 0
