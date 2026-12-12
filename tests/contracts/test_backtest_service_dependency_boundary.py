"""Boundary contract: BacktestService must not import the deploy runtime."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]
BACKTEST_SERVICE = ROOT / "quant" / "services" / "backtest_service.py"
BACKTEST_RUNTIME = ROOT / "quant" / "services" / "backtest_service_runtime.py"


def test_backtest_service_has_no_deploy_import_boundary_escape():
    source = BACKTEST_SERVICE.read_text(encoding="utf-8")
    assert "sys.path.insert" not in source
    assert "import core as _core" not in source
    assert "from quant.services.backtest_service_runtime import" in source


def test_backtest_runtime_core_is_owned_by_quant_layer():
    assert BACKTEST_RUNTIME.is_file()
    source = BACKTEST_RUNTIME.read_text(encoding="utf-8")
    assert "sys.path.insert" not in source
    assert "import core" not in source
    assert "from deploy" not in source

    from quant.services import backtest_service as service
    from quant.services.backtest_service_runtime import _RuntimeCoreAdapter

    assert isinstance(service._core, _RuntimeCoreAdapter)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("600519", "sh600519"),
        ("000001", "sz000001"),
        ("300750", "sz300750"),
        ("688981", "sh688981"),
        ("430047", "bj430047"),
        ("920001", "bj920001"),
        ("00700", "hk00700"),
        ("sh600519", "sh600519"),
    ],
)
def test_runtime_core_preserves_legacy_norm_code(raw: str, expected: str):
    from quant.services.backtest_service import _core

    assert _core.norm_code(raw) == expected


def test_runtime_core_delegates_signals_to_pure_strategy_layer():
    from quant.backtest.strategy import generate_signals
    from quant.services.backtest_service import _core

    closes = [3.0, 4.0, 3.0, 4.0, 3.0, 4.0, 3.0, 4.0]
    bars = [{"close": close} for close in closes]

    actual = _core.signals_ma(closes, 2, 3)
    expected = generate_signals(bars, "ma_cross", {"short": 2, "long": 3})

    assert actual == expected


def test_backtest_service_core_remains_patchable(monkeypatch):
    from quant.services import backtest_service as service

    replacement = SimpleNamespace(
        norm_code=lambda code: "patched",
        signals_ma=lambda closes, short, long_: ["patched"],
    )
    monkeypatch.setattr(service, "_core", replacement)

    app = service.BacktestService()
    assert app.runtime._core.norm_code("600519") == "patched"
    assert app.runtime._core.signals_ma([1.0, 2.0], 1, 2) == ["patched"]


def test_legacy_tencent_klines_patch_flows_through_provider(monkeypatch):
    from quant.services import backtest_service as service

    calls = []

    def fake_bars(code, start, end):
        calls.append((code, start, end))
        return [{"date": "2018-01-01", "open": 1.0, "close": 1.0,
                 "high": 1.0, "low": 1.0, "volume": 1.0}]

    monkeypatch.setattr(service._core, "tencent_klines", fake_bars)
    fetch_fn, source = service._resolve_data_source({"data_source": "tencent"})
    bars = fetch_fn("sh600519", "2018-01-01", "2018-01-31")

    assert source == "tencent"
    assert calls == [("sh600519", "2018-01-01", "2018-01-31")]
    assert bars[0]["date"] == "2018-01-01"
