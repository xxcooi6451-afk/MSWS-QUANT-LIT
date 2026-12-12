"""F17 / G12：LegacyBacktestAdapter 契约（任务书 §14/§16.3）。

旧 API 请求 → Canonical Backtest Config；适配器只解析，不执行回测。
旧格式兼容：strategy_id 命名策略 或 type+params 内联策略。
"""
from __future__ import annotations

import pytest

from quant.exceptions import ConfigurationError
from quant.store import LegacyBacktestAdapter

CANONICAL_KEYS = {
    "symbol", "start_time", "end_time", "initial_cash",
    "fee", "slippage", "strategy_type", "strategy_params",
    "execution_timing",
}


class TestCanonicalShape:
    def test_output_keys_fixed(self):
        cfg = LegacyBacktestAdapter.from_request({"code": "600519"})
        assert set(cfg) == CANONICAL_KEYS
        assert cfg["execution_timing"] == "next_open"

    def test_data_source_passthrough(self):
        cfg = LegacyBacktestAdapter.from_request({
            "code": "600519", "data_source": "tdx",
        })
        assert cfg["data_source"] == "tdx"
        assert CANONICAL_KEYS.issubset(cfg)

    def test_full_request_mapping(self):
        cfg = LegacyBacktestAdapter.from_request({
            "code": "600519", "start": "2018-01-01", "end": "2018-12-31",
            "cash": 200000, "fee": 0.0005, "slippage": 0.002,
            "type": "macd", "params": {"fast": 12, "slow": 26, "sig": 9},
        })
        assert cfg["symbol"] == "600519"
        assert cfg["start_time"] == "2018-01-01"
        assert cfg["end_time"] == "2018-12-31"
        assert cfg["initial_cash"] == 200000.0
        assert cfg["fee"] == 0.0005
        assert cfg["slippage"] == 0.002
        assert cfg["strategy_type"] == "macd"
        assert cfg["strategy_params"] == {"fast": 12, "slow": 26, "sig": 9}

    def test_defaults_applied(self):
        cfg = LegacyBacktestAdapter.from_request({"code": "sh600519"})
        assert cfg["initial_cash"] == 100000.0
        # C1：DEFAULTS 与请求同为百分数语义，换算唯一发生在 map_frontend_params
        assert cfg["fee"] == 0.03
        assert cfg["slippage"] == 0.1
        assert cfg["strategy_type"] == "ma_cross"
        assert cfg["strategy_params"] == {}


class TestLegacyFormatCompat:
    """§16.3：strategy_id 或 type+params 两种旧格式都兼容。"""

    def test_strategy_id_format(self):
        cfg = LegacyBacktestAdapter.from_request({
            "code": "000001", "strategy_id": "kdj"})
        assert cfg["strategy_type"] == "kdj"

    def test_type_params_format(self):
        cfg = LegacyBacktestAdapter.from_request({
            "code": "000001", "type": "ma_cross",
            "params": {"short": 5, "long": 20}})
        assert cfg["strategy_type"] == "ma_cross"
        assert cfg["strategy_params"] == {"short": 5, "long": 20}

    def test_symbol_alias_accepted(self):
        cfg = LegacyBacktestAdapter.from_request({"symbol": "600519"})
        assert cfg["symbol"] == "600519"


class TestRejection:
    def test_missing_symbol_raises(self):
        with pytest.raises(ConfigurationError):
            LegacyBacktestAdapter.from_request({"type": "macd"})

    def test_non_dict_request_raises(self):
        with pytest.raises(ConfigurationError):
            LegacyBacktestAdapter.from_request(["not", "a", "dict"])

    def test_non_dict_params_raises(self):
        with pytest.raises(ConfigurationError):
            LegacyBacktestAdapter.from_request({"code": "600519", "params": "x"})

    def test_non_next_open_timing_rejected(self):
        """P0 只支持 next_open；显式请求其他 timing 不得静默降级。"""
        with pytest.raises(ConfigurationError):
            LegacyBacktestAdapter.from_request({
                "code": "600519", "execution_timing": "same_bar_close"})

    def test_output_params_is_isolated_copy(self):
        """canonical 的 strategy_params 是副本，回写外部 dict 不污染输出。"""
        params = {"short": 5}
        cfg = LegacyBacktestAdapter.from_request(
            {"code": "600519", "params": params})
        params["short"] = 99
        assert cfg["strategy_params"]["short"] == 5
