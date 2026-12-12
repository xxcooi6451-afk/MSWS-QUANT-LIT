"""ML selection integration with the production backtest service."""

from __future__ import annotations

import hashlib
import json
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

import quant.services.backtest_service as bs
from quant.ml.models import create_model
from quant.ml.strategy import MLSelectionStrategy
from quant.portfolio.risk import PositionCap
from quant.services.backtest_service_config import bars_to_panel
from quant.services.backtest_service_execution import BacktestExecutionMixin

if TYPE_CHECKING:
    from pathlib import Path

    import pytest


def _bars() -> list[dict[str, object]]:
    return [
        {
            "date": date,
            "open": 10.0,
            "close": 10.0,
            "high": 10.0,
            "low": 10.0,
            "volume": 1_000,
        }
        for date in ("2024-01-02", "2024-01-03", "2024-01-04")
    ]


def _dump_ump_model(path: Path) -> Path:
    from quant.ump.dataset import TradeSample
    from quant.ump.main import UmpConfig, UmpMain

    samples = []
    for i in range(20):
        good = i % 2 == 0
        samples.append(TradeSample(
            "AAA",
            f"event-{i}",
            f"symbol-{i}",
            {"price_rank_20": 0.2 if good else 0.9, "vol_5": 0.01},
            pnl=100.0 if good else -100.0,
            label=1 if good else 0,
        ))
    model = UmpMain(UmpConfig(n_components=2, bad_ratio_threshold=0.6))
    model.fit(samples)
    return model.dump(path)


def test_service_prepares_ml_mode_without_silent_position_cap() -> None:
    class _Core:
        @staticmethod
        def norm_code(code: str) -> str:
            return code

    class _App:
        _core = _Core()

        @staticmethod
        def _resolve_data_source(config: dict[str, Any]) -> tuple[object, str]:
            del config

            def fetch(code: str, start: str, end: str) -> list[dict[str, object]]:
                del code, start, end
                return _bars()

            return fetch, "test"

    service = object.__new__(BacktestExecutionMixin)
    config = {
        "portfolio": {"codes": ["AAA"], "mode": "ml_selection"},
        "cash": 100_000.0,
        "fee_rate": 0.0,
        "slippage_rate": 0.0,
    }

    prepared = service._prepare_portfolio_run(_App(), config, "run-1")

    assert prepared["max_position_pct"] == 1.0

    config["max_position_pct"] = 0.25
    prepared = service._prepare_portfolio_run(_App(), config, "run-2")

    assert prepared["max_position_pct"] == 0.25


def test_service_builds_ml_targets_from_production_bars(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    factory_call: dict[str, Any] = {}
    strategy_call: dict[str, Any] = {}

    class _Strategy:
        @staticmethod
        def diagnostics_report() -> dict[str, Any]:
            return {"rebalances": []}

        def build_strategy_config(
            self,
            universe: list[str],
            panel: dict[str, pd.DataFrame],
            prices: pd.DataFrame,
            **extra: Any,
        ) -> dict[str, Any]:
            strategy_call.update(
                universe=universe,
                panel=panel,
                prices=prices,
                extra=extra,
            )
            return {
                "targets": {"AAA": [100, 100, 100]},
                "cash": 100_000.0,
                **extra,
            }

    def create_strategy(factor_ids: list[str], **kwargs: Any) -> _Strategy:
        factory_call.update(factor_ids=factor_ids, kwargs=kwargs)
        return _Strategy()

    monkeypatch.setattr("quant.ml.create_ml_strategy", create_strategy)
    service = object.__new__(BacktestExecutionMixin)
    app = SimpleNamespace(_bars_to_panel=bars_to_panel, RUNS_D="runs")
    prepared = {
        "run_id": "run-ml",
        "port": {
            "mode": "ml_selection",
            "ml": {
                "factor_ids": ["mom_20"],
                "model_name": "ridge",
                "top_n": 3,
                "run_manifest_path": "custom-manifest.json",
            },
        },
        "codes": ["AAA"],
        "cash0": 100_000.0,
        "fee": 0.0,
        "max_position_pct": 0.25,
        "bars_map": {"AAA": _bars()},
    }

    config = service._build_portfolio_strategy_config(app, prepared)

    assert factory_call == {
        "factor_ids": ["mom_20"],
        "kwargs": {
            "model_name": "ridge",
            "top_n": 3,
            "run_manifest_path": "custom-manifest.json",
            "run_id": "run-ml",
            "cash": 100_000.0,
        },
    }
    assert strategy_call["universe"] == ["AAA"]
    assert strategy_call["extra"] == {
        "cash": 100_000.0,
        "max_position_pct": 0.25,
    }
    assert strategy_call["prices"].equals(strategy_call["panel"]["close"])
    assert config["targets"] == {"AAA": [100, 100, 100]}
    assert config["max_position_pct"] == 0.25


def test_service_runs_ml_selection_end_to_end(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _Core:
        @staticmethod
        def norm_code(code: str) -> str:
            return code.strip().lower()

        @staticmethod
        def tencent_klines(
            code: str,
            start: str,
            end: str,
        ) -> list[dict[str, object]]:
            del code, start, end
            return _bars()

    def generate_targets(
        self: MLSelectionStrategy,
        universe: list[str],
        panel: dict[str, pd.DataFrame],
        prices: pd.DataFrame,
        *,
        as_of: str | None = None,
    ) -> dict[str, list[int]]:
        del self, panel, prices, as_of
        return {symbol: [3_000, 3_000, 3_000] for symbol in universe}

    monkeypatch.setattr(bs, "_core", _Core())
    monkeypatch.setattr(
        "quant.data.provider._core.tencent_klines",
        _Core.tencent_klines,
    )
    monkeypatch.setattr(
        MLSelectionStrategy,
        "generate_targets",
        generate_targets,
    )
    monkeypatch.setattr(bs, "RUNS_D", str(tmp_path / "runs"))
    monkeypatch.setattr(bs, "DB_PATH", str(tmp_path / "test.db"))
    monkeypatch.setattr(bs, "SETTINGS_P", tmp_path / "settings.json")

    record = bs.BacktestService().run({
        "engine_version": "portfolio",
        "data_source": "tencent",
        "start": "2024-01-02",
        "end": "2024-01-04",
        "cash": 100_000.0,
        "fee": 0.0,
        "slippage": 0.0,
        "max_order_value_pct": 1.0,
        "portfolio": {
            "codes": ["AAA"],
            "mode": "ml_selection",
            "ml": {"factor_ids": []},
        },
    })

    assert record["strategy"] == "ML 选股"
    assert record["params"]["portfolio"]["mode"] == "ml_selection"
    assert len(record["trades"]) == 1
    assert record["trades"][0]["date"] == "2024-01-03"
    assert record["trades"][0]["qty"] == 3_000
    assert record["cancelled"] == []

    saved = json.loads(
        (tmp_path / "runs" / f"{record['id']}.json").read_text(encoding="utf-8")
    )
    assert saved["strategy"] == "ML 选股"
    assert saved["trades"] == record["trades"]


def test_service_runs_real_ridge_pipeline_before_portfolio_execution(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dates = pd.bdate_range("2024-01-02", periods=36)
    symbols = ("aaa", "bbb")
    factor_ids = ["mom_20", "vol_20"]
    horizon = 1
    purge_bars = 1
    min_train_samples = 10
    fits: list[tuple[np.ndarray, np.ndarray]] = []
    predictions: list[np.ndarray] = []

    def market_bars(
        code: str,
        start: str,
        end: str,
    ) -> list[dict[str, object]]:
        del start, end
        offset = 0.0 if code == "aaa" else 10.0
        direction = 1.0 if code == "aaa" else -1.0
        bars = []
        for i, date in enumerate(dates):
            close = 10.0 + offset + direction * 0.05 * i + 0.1 * np.sin(i / 3)
            bars.append({
                "date": date.strftime("%Y-%m-%d"),
                "open": close,
                "close": close,
                "high": close * 1.01,
                "low": close * 0.99,
                "volume": 1_000_000,
            })
        return bars

    class _Core:
        @staticmethod
        def norm_code(code: str) -> str:
            return code.strip().lower()

        @staticmethod
        def tencent_klines(
            code: str,
            start: str,
            end: str,
        ) -> list[dict[str, object]]:
            return market_bars(code, start, end)

    real_create_model = create_model

    def recording_create_model(name: str, **params: Any) -> Any:
        model = real_create_model(name, **params)
        real_fit = model.fit
        real_predict = model.predict

        def fit(X: np.ndarray, y: np.ndarray, **kwargs: Any) -> Any:
            fits.append((X.copy(), y.copy()))
            return real_fit(X, y, **kwargs)

        def predict(X: np.ndarray) -> np.ndarray:
            result: np.ndarray = np.asarray(real_predict(X))
            predictions.append(result.copy())
            return result

        monkeypatch.setattr(model, "fit", fit)
        monkeypatch.setattr(model, "predict", predict)
        return model

    def select_aaa(
        self: MLSelectionStrategy,
        scores: dict[str, float],
        universe: list[str],
        returns_window: pd.DataFrame | None = None,
    ) -> dict[str, float]:
        del self, universe, returns_window
        return {"aaa": 1.0} if scores else {}

    monkeypatch.setattr(bs, "_core", _Core())
    monkeypatch.setattr(
        "quant.data.provider._core.tencent_klines",
        _Core.tencent_klines,
    )
    monkeypatch.setattr("quant.ml.strategy.create_model", recording_create_model)
    monkeypatch.setattr(MLSelectionStrategy, "_select_weights", select_aaa)
    monkeypatch.setattr(bs, "RUNS_D", str(tmp_path / "runs"))
    monkeypatch.setattr(bs, "DB_PATH", str(tmp_path / "test.db"))
    monkeypatch.setattr(bs, "SETTINGS_P", tmp_path / "settings.json")

    record = bs.BacktestService().run({
        "engine_version": "portfolio",
        "data_source": "tencent",
        "start": dates[0].strftime("%Y-%m-%d"),
        "end": dates[-1].strftime("%Y-%m-%d"),
        "cash": 100_000.0,
        "fee": 0.0,
        "slippage": 0.0,
        "max_order_value_pct": 1.0,
        "portfolio": {
            "codes": list(symbols),
            "mode": "ml_selection",
            "ml": {
                "factor_ids": factor_ids,
                "model_name": "ridge",
                "horizon": horizon,
                "train_window_bars": 30,
                "min_train_samples": min_train_samples,
                "purge_bars": purge_bars,
                "rebalance_freq": "D",
                "top_n": 1,
                "max_weight": 1.0,
            },
        },
    })

    assert fits, "the service never fitted the real Ridge model"
    assert len(predictions) == len(fits)
    assert all(X.shape[1] == len(factor_ids) and len(X) == len(y) for X, y in fits)
    assert all(np.isfinite(X).all() and np.isfinite(y).all() for X, y in fits)
    assert all(prediction.shape == (len(symbols),) for prediction in predictions)

    buys = [trade for trade in record["trades"] if trade["side"] == "buy"]
    assert buys
    assert buys[0]["security_id"] == "aaa"
    train_days = (min_train_samples + len(symbols) - 1) // len(symbols)
    first_fit_pos = 20 + train_days + purge_bars + horizon - 1
    signal_date = dates[first_fit_pos]
    fill_date = dates[first_fit_pos + 1]
    signal_close = 10.0 + 0.05 * first_fit_pos + 0.1 * np.sin(first_fit_pos / 3)
    expected_qty = int(100_000.0 / signal_close / 100) * 100
    assert buys[0]["signal_time"] == f"{signal_date:%Y-%m-%d}T15:00:00"
    assert buys[0]["date"] == fill_date.strftime("%Y-%m-%d")
    assert buys[0]["qty"] == expected_qty
    assert record["cancelled"] == []

    diagnostics = record["ml_diagnostics"]
    assert diagnostics["model"] == "ridge"
    assert diagnostics["factor_ids"] == factor_ids
    assert diagnostics["horizon"] == horizon
    assert diagnostics["purge_bars"] == purge_bars
    assert diagnostics["min_train_samples"] == min_train_samples
    manifest_info = diagnostics["run_manifest"]
    assert manifest_info is not None
    manifest_path = tmp_path / "runs" / f"{record['id']}.ml_manifest.json"
    assert manifest_info["path"] == str(manifest_path)
    assert manifest_info["run_id"] == record["id"]
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["run_id"] == record["id"]
    assert manifest["component"] == "ml_selection"
    assert manifest["model"] == "ridge"
    assert manifest["inputs"]["panel"]
    fitted = [row for row in diagnostics["rebalances"] if row["scores"]]
    assert len(fitted) == len(fits)
    assert [row["n_train"] for row in fitted] == [len(y) for _, y in fits]
    assert all(row["selected"] == ["aaa"] for row in fitted)

    saved = json.loads(
        (tmp_path / "runs" / f"{record['id']}.json").read_text(encoding="utf-8")
    )
    assert saved["ml_diagnostics"] == diagnostics


def test_service_applies_declarative_ml_risk_chain_and_persists_rejection(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dates = pd.bdate_range("2024-01-02", periods=36)

    def market_bars(
        code: str,
        start: str,
        end: str,
    ) -> list[dict[str, object]]:
        del code, start, end
        return [
            {
                "date": date.strftime("%Y-%m-%d"),
                "open": 10.0 + 0.05 * i,
                "close": 10.0 + 0.05 * i,
                "high": (10.0 + 0.05 * i) * 1.01,
                "low": (10.0 + 0.05 * i) * 0.99,
                "volume": 1_000_000,
            }
            for i, date in enumerate(dates)
        ]

    class _Core:
        @staticmethod
        def norm_code(code: str) -> str:
            return code.strip().lower()

        @staticmethod
        def tencent_klines(
            code: str,
            start: str,
            end: str,
        ) -> list[dict[str, object]]:
            return market_bars(code, start, end)

    def select_aaa(
        self: MLSelectionStrategy,
        scores: dict[str, float],
        universe: list[str],
        returns_window: pd.DataFrame | None = None,
    ) -> dict[str, float]:
        del self, universe, returns_window
        return {"aaa": 1.0} if scores else {}

    monkeypatch.setattr(bs, "_core", _Core())
    monkeypatch.setattr(
        "quant.data.provider._core.tencent_klines",
        _Core.tencent_klines,
    )
    monkeypatch.setattr(MLSelectionStrategy, "_select_weights", select_aaa)
    monkeypatch.setattr(bs, "RUNS_D", str(tmp_path / "runs"))
    monkeypatch.setattr(bs, "DB_PATH", str(tmp_path / "test.db"))
    monkeypatch.setattr(bs, "SETTINGS_P", tmp_path / "settings.json")

    record = bs.BacktestService().run({
        "engine_version": "portfolio",
        "data_source": "tencent",
        "start": dates[0].strftime("%Y-%m-%d"),
        "end": dates[-1].strftime("%Y-%m-%d"),
        "cash": 100_000.0,
        "fee": 0.0,
        "slippage": 0.0,
        "max_order_value_pct": 1.0,
        "portfolio": {
            "codes": ["AAA"],
            "mode": "ml_selection",
            "ml": {
                "factor_ids": ["mom_20", "vol_20"],
                "model_name": "ridge",
                "horizon": 1,
                "train_window_bars": 30,
                "min_train_samples": 5,
                "purge_bars": 1,
                "rebalance_freq": "D",
                "top_n": 1,
                "max_weight": 1.0,
            },
            "risk_chain": [{"type": "PositionCap", "max_qty": 50}],
        },
    })

    assert record["trades"] == []
    assert record["cancelled"] == []
    assert record["rejected"]
    assert record["rejected"][0] == {
        "security_id": "aaa",
        "plugin": "position_cap",
        "reason": "position_cap",
        "date": dates[27].strftime("%Y-%m-%d"),
    }
    assert {row["reason"] for row in record["rejected"]} == {"position_cap"}
    assert record["params"]["portfolio"]["risk_chain"] == [{
        "type": "PositionCap",
        "max_qty": 50,
    }]
    manifest_info = record["ml_diagnostics"]["run_manifest"]
    assert manifest_info["run_id"] == record["id"]
    assert any(
        row["scores"] for row in record["ml_diagnostics"]["rebalances"]
    )

    saved = json.loads(
        (tmp_path / "runs" / f"{record['id']}.json").read_text(encoding="utf-8")
    )
    assert saved["rejected"] == record["rejected"]
    assert saved["ml_diagnostics"] == record["ml_diagnostics"]


def test_service_combines_ml_risk_chain_with_ump_baseline(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dates = pd.bdate_range("2024-01-02", periods=45)
    model_path = _dump_ump_model(tmp_path / "ump.json")

    def market_bars(
        code: str,
        start: str,
        end: str,
    ) -> list[dict[str, object]]:
        del code, start, end
        bars = []
        for i, date in enumerate(dates):
            close = 10.0 * 1.08**i
            bars.append({
                "date": date.strftime("%Y-%m-%d"),
                "open": close,
                "close": close,
                "high": close * 1.01,
                "low": close * 0.99,
                "volume": 1_000_000,
            })
        return bars

    class _Core:
        @staticmethod
        def norm_code(code: str) -> str:
            return code.strip().lower()

        @staticmethod
        def tencent_klines(
            code: str,
            start: str,
            end: str,
        ) -> list[dict[str, object]]:
            return market_bars(code, start, end)

    def select_aaa(
        self: MLSelectionStrategy,
        scores: dict[str, float],
        universe: list[str],
        returns_window: pd.DataFrame | None = None,
    ) -> dict[str, float]:
        del self, universe, returns_window
        return {"aaa": 1.0} if scores else {}

    monkeypatch.setattr(bs, "_core", _Core())
    monkeypatch.setattr(
        "quant.data.provider._core.tencent_klines",
        _Core.tencent_klines,
    )
    monkeypatch.setattr(MLSelectionStrategy, "_select_weights", select_aaa)
    monkeypatch.setattr(bs, "RUNS_D", str(tmp_path / "runs"))
    monkeypatch.setattr(bs, "DB_PATH", str(tmp_path / "test.db"))
    monkeypatch.setattr(bs, "SETTINGS_P", tmp_path / "settings.json")

    record = bs.BacktestService().run({
        "engine_version": "portfolio",
        "data_source": "tencent",
        "start": dates[0].strftime("%Y-%m-%d"),
        "end": dates[-1].strftime("%Y-%m-%d"),
        "cash": 100_000.0,
        "fee": 0.0,
        "slippage": 0.0,
        "max_order_value_pct": 1.0,
        "portfolio": {
            "codes": ["AAA"],
            "mode": "ml_selection",
            "ml": {
                "factor_ids": ["mom_20", "vol_20"],
                "model_name": "ridge",
                "horizon": 1,
                "train_window_bars": 30,
                "min_train_samples": 5,
                "purge_bars": 1,
                "rebalance_freq": "D",
                "top_n": 1,
                "max_weight": 1.0,
            },
            "risk_chain": [PositionCap(max_qty=500)],
            "ump": {"model_path": str(model_path)},
        },
    })

    assert record["ump_enabled"] is True
    rebalances = record["ml_diagnostics"]["rebalances"]
    assert record["rejected"], {
        "trades": record["trades"],
        "cancelled": record["cancelled"],
        "fit_count": sum(bool(row["scores"]) for row in rebalances),
        "selected": [
            row for row in rebalances if row["scores"] or row["selected"]
        ],
        "last_rebalances": rebalances[-3:],
    }
    assert record["rejected"][0]["plugin"] == "position_cap"
    assert record["rejected"][0]["date"] == dates[27].strftime("%Y-%m-%d")
    assert {row["plugin"] for row in record["rejected"]} == {
        "position_cap", "ump_main",
    }, record["rejected"]
    assert record["ump_rejected"] == [
        row for row in record["rejected"] if row["plugin"] == "ump_main"
    ]
    assert record["ump_rejected"]
    assert record["ump_impact"]["blocked"] == len(record["ump_rejected"])
    assert record["ump_impact"]["without_nav"]
    assert record["ump_model"]["registered"] is False
    assert record["ump_model"]["artifact_digest"] == hashlib.sha256(
        model_path.read_bytes()
    ).hexdigest()

    saved = json.loads(
        (tmp_path / "runs" / f"{record['id']}.json").read_text(encoding="utf-8")
    )
    assert saved["ump_rejected"] == record["ump_rejected"]
    assert saved["ump_impact"] == record["ump_impact"]
    assert saved["ump_model"] == record["ump_model"]
