"""PR-01 / G1 门禁：MACD 参数键名契约。

canonical 键名为 sig；旧键 signal 仅作兼容输入，不得静默吞掉 sig。
"""
from quant.backtest import strategy as _strategy


class _FakeCore:
    captured = None

    @staticmethod
    def signals_macd(closes, fast, slow, signal):
        _FakeCore.captured = (fast, slow, signal)
        return [0] * len(closes)


def _run(params):
    orig = _strategy._core
    _strategy._core = _FakeCore
    try:
        _strategy._signals_macd([{"close": 1.0}] * 3, params)
    finally:
        _strategy._core = orig
    return _FakeCore.captured


def test_sig_key_is_used():
    assert _run({"fast": 12, "slow": 26, "sig": 7}) == (12, 26, 7)


def test_legacy_signal_key_still_accepted():
    assert _run({"fast": 12, "slow": 26, "signal": 6}) == (12, 26, 6)


def test_sig_takes_precedence_over_signal():
    assert _run({"fast": 1, "slow": 2, "sig": 5, "signal": 9}) == (1, 2, 5)


def test_default_when_absent():
    assert _run({}) == (12, 26, 9)
