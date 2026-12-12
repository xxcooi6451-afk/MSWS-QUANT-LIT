"""涨跌停判定的板块自适应、默认启用与服务层解析（回归测试）。

背景：默认策略把 10% 宽度套用到所有板块，会把北交所 +10% 的正常波动
误判为涨停；而默认关闭又会把一字板当可成交并高估收益。
"""
from __future__ import annotations

from quant.backtest.corporate_actions import PriceLimitPolicy
from quant.context import BacktestContext
from quant.lineage import RunLineage
from quant.policies import (
    CostPolicy,
    ExecutionPolicy,
    blocked_by_price_limit,
    default_price_limit_policy,
    effective_limit_pct,
)
from quant.portfolio.engine import PortfolioEngine
from quant.services.backtest_service_config import resolve_price_limit_policy


class TestBoardWidth:
    def test_effective_pct_by_board(self):
        policy = PriceLimitPolicy(enabled=True)
        assert effective_limit_pct(policy, "600000") == 0.10
        assert effective_limit_pct(policy, "300750") == 0.20
        assert effective_limit_pct(policy, "688981") == 0.20
        assert effective_limit_pct(policy, "830799") == 0.30

    def test_unknown_symbol_falls_back_to_configured_width(self):
        policy = PriceLimitPolicy(enabled=True)
        assert effective_limit_pct(policy, None) == 0.10

    def test_explicit_non_default_width_overrides_board_rule(self):
        policy = PriceLimitPolicy(enabled=True, upper_limit_pct=0.05,
                                  lower_limit_pct=0.05)
        assert effective_limit_pct(policy, "300750") == 0.05


class TestBlocking:
    def test_main_board_ten_pct_blocks_buy(self):
        policy = PriceLimitPolicy(enabled=True)
        assert blocked_by_price_limit(1, 10.0, 11.0, policy, "600000") is True

    def test_chinext_ten_pct_is_not_a_limit(self):
        policy = PriceLimitPolicy(enabled=True)
        assert blocked_by_price_limit(1, 10.0, 11.0, policy, "300750") is False
        assert blocked_by_price_limit(1, 10.0, 12.0, policy, "300750") is True

    def test_bse_twenty_pct_is_not_a_limit(self):
        policy = PriceLimitPolicy(enabled=True)
        assert blocked_by_price_limit(1, 10.0, 12.0, policy, "830799") is False
        assert blocked_by_price_limit(1, 10.0, 13.0, policy, "830799") is True

    def test_limit_down_only_blocks_sell(self):
        policy = PriceLimitPolicy(enabled=True)
        assert blocked_by_price_limit(-1, 10.0, 9.0, policy, "600000") is True
        assert blocked_by_price_limit(1, 10.0, 9.0, policy, "600000") is False

    def test_disabled_policy_never_blocks(self):
        policy = PriceLimitPolicy(enabled=False)
        assert blocked_by_price_limit(1, 10.0, 11.0, policy, "600000") is False

    def test_none_policy_never_blocks(self):
        assert blocked_by_price_limit(1, 10.0, 11.0, None, "600000") is False

    def test_missing_prev_close_never_blocks(self):
        policy = PriceLimitPolicy(enabled=True)
        assert blocked_by_price_limit(1, None, 11.0, policy, "600000") is False


class TestDefaultPolicy:
    def test_default_policy_is_enabled(self):
        assert default_price_limit_policy().enabled is True


class TestServiceResolution:
    def test_default_enables_limits_in_both_profiles(self):
        for profile in ("development", "production"):
            policy = resolve_price_limit_policy({}, profile)
            assert policy is not None and policy.enabled is True

    def test_development_allows_explicit_disable(self):
        config = {"price_limit_policy": None}
        assert resolve_price_limit_policy(config, "development") is None

    def test_production_cannot_disable(self):
        config = {"price_limit_policy": None}
        policy = resolve_price_limit_policy(config, "production")
        assert policy is not None and policy.enabled is True

    def test_explicit_policy_object_wins(self):
        custom = PriceLimitPolicy(enabled=True, upper_limit_pct=0.2,
                                  lower_limit_pct=0.2)
        config = {"price_limit_policy": custom}
        assert resolve_price_limit_policy(config, "development") is custom


def _bars(second_open: float):
    return [
        {"date": "2026-01-05", "open": 10.0, "high": 10.0,
         "low": 10.0, "close": 10.0, "volume": 100000},
        {"date": "2026-01-06", "open": second_open, "high": second_open,
         "low": second_open, "close": second_open, "volume": 100000},
        {"date": "2026-01-07", "open": second_open, "high": second_open,
         "low": second_open, "close": second_open, "volume": 100000},
    ]


def _run(bars, security_id):
    context = BacktestContext(
        run_id="board-width", strategy_id="t", strategy_version="1",
        snapshot_id="s", universe_id="u", universe_version="1",
        calendar_id="CN_A", timezone="Asia/Shanghai",
        start_date=bars[0]["date"], end_date=bars[-1]["date"],
        execution_policy=ExecutionPolicy(timing="next_open", max_wait_bars=2),
        cost_policy=CostPolicy(fee_rate=0.0, slippage_rate=0.0),
        random_seed=1, simulation_time=bars[0]["date"] + "T15:00:00",
        data={"bars": {security_id: bars}},
        lineage=RunLineage(run_id="board-width",
                           created_at=bars[0]["date"] + "T00:00:00"),
        price_limit_policy=default_price_limit_policy(),
    )
    return PortfolioEngine().run(
        context=context,
        strategy_config={"targets": {security_id: [100, 100, 100]},
                         "cash": 100000.0},
    )


class TestEngineBoardAwareness:
    def test_bse_ten_pct_move_fills_next_open(self):
        result = _run(_bars(11.0), "833171")
        assert result.trades
        assert result.trades[0]["date"] == "2026-01-06"

    def test_bse_thirty_pct_move_defers(self):
        result = _run(_bars(13.0), "833171")
        assert result.trades
        assert result.trades[0]["date"] == "2026-01-07"
