"""F21-16.3 单元测试：BacktestService._normalize_config canonical → legacy 键。

canonical 来自 LegacyBacktestAdapter 固定 9 键；旧调用方直传 legacy 键必须零变化。
"""
from quant.services.backtest_service import _normalize_config


def test_canonical_keys_mapped():
    cfg = _normalize_config({
        "symbol": "sh600519", "start_time": "2018-01-01", "end_time": "2018-12-31",
        "initial_cash": 100000.0, "fee": 0.0003, "slippage": 0.001,
        "strategy_type": "macd", "strategy_params": {"fast": 12, "slow": 26, "sig": 9},
        "execution_timing": "next_open",
    })
    assert cfg["code"] == "sh600519"
    assert cfg["start"] == "2018-01-01"
    assert cfg["end"] == "2018-12-31"
    assert cfg["cash"] == 100000.0
    assert cfg["type"] == "macd"
    assert cfg["params"] == {"fast": 12, "slow": 26, "sig": 9}
    assert cfg["engine_version"] == "next_open"


def test_legacy_keys_take_precedence():
    cfg = _normalize_config({"code": "sz000001", "symbol": "sh600519",
                             "type": "rsi", "strategy_type": "macd"})
    assert cfg["code"] == "sz000001"
    assert cfg["type"] == "rsi"


def test_pure_legacy_config_unchanged():
    legacy = {"code": "sh600519", "start": "2019-01-01", "end": "2019-12-31",
              "cash": 50000, "type": "ma_cross", "params": {"short": 5, "long": 20},
              "engine_version": "legacy", "_dual_track": True}
    cfg = _normalize_config(legacy)
    assert cfg == legacy
    assert cfg is not legacy


def test_engine_version_explicit_beats_execution_timing():
    cfg = _normalize_config({"engine_version": "legacy", "execution_timing": "next_open"})
    assert cfg["engine_version"] == "legacy"


def test_non_dict_and_empty_passthrough():
    assert _normalize_config(None) is None
    assert _normalize_config({}) == {}
