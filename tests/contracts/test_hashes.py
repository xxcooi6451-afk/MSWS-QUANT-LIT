"""S3: 三 hash 权威实现契约测试。"""

from quant.backtest.hashes import (
    canonical_json,
    config_hash,
    environment_hash,
    parameter_hash,
)


def test_parameter_hash_stable_and_order_insensitive():
    a = {"short": 5, "long": 20}
    b = {"long": 20, "short": 5}
    assert parameter_hash(a) == parameter_hash(b)
    assert len(parameter_hash(a)) == 64
    assert parameter_hash(a) != parameter_hash({"short": 5, "long": 21})


def test_parameter_hash_matches_legacy_algorithm():
    import hashlib
    import json
    params = {"short": 5, "long": 20}
    legacy = hashlib.sha256(
        json.dumps(params, sort_keys=True, ensure_ascii=False
                   ).encode()).hexdigest()
    assert parameter_hash(params) == legacy


def test_legacy_adapter_delegates_to_authoritative_hash():
    from quant.store.legacy_adapter import parameter_hash_from_params
    params = {"short": 5, "long": 20}
    assert parameter_hash_from_params(params) == parameter_hash(params)


def test_backtest_service_delegates_to_authoritative_hash():
    from quant.services.backtest_service import _parameter_hash
    params = {"short": 5, "long": 20}
    assert _parameter_hash(params) == parameter_hash(params)


def test_config_hash_covers_symbol_window_strategy_params():
    base = {"symbol": "sh600519", "start": "2026-01-01", "end": "2026-03-01",
            "strategy_type": "ma_cross", "params": {"short": 5},
            "cash": 100000.0, "fee": 0.0003, "slippage": 0.001}
    same = dict(base, params={"short": 5})
    assert config_hash(base) == config_hash(same)
    assert config_hash(base) != config_hash(dict(base, start="2026-02-01"))
    assert config_hash(base) != config_hash(dict(base, params={"short": 6}))
    assert len(config_hash(base)) == 64


def test_environment_hash_deterministic():
    assert environment_hash() == environment_hash()
    assert len(environment_hash()) == 64


def test_canonical_json_handles_unicode_and_numbers():
    s = canonical_json({"策略": "双均线", "v": 1.5})
    assert "双均线" in s


def test_hashes_accept_empty_params():
    assert len(parameter_hash({})) == 64
    assert len(config_hash({})) == 64
