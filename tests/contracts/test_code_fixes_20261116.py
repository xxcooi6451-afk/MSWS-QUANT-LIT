"""Regression guards for the 2026-11-16 repair sprint."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from quant.backtest.data_provenance import bars_sha256 as provenance_bars_sha256
from quant.backtest.hashes import (
    bars_sha256 as canonical_bars_sha256,
)
from quant.backtest.hashes import (
    code_commit,
    environment_hash,
)
from quant.common.errors import ConfigurationError
from quant.data.snapshot import SnapshotManager
from quant.engine_v2 import run_next_open
from quant.execution import ExecutionTiming as ExecutionAdapterTiming
from quant.factors.mining.gp_v2.statistics.multiple_testing import p_value_from_icir
from quant.policies import (
    CostPolicy,
    ExecutionPolicy,
    PriceLimitPolicy,
    blocked_by_price_limit,
)
from quant.policies import (
    ExecutionTiming as PolicyExecutionTiming,
)
from quant.services.backtest_service_config import bars_sha256 as service_bars_sha256
from quant.services.backtest_service_execution import BacktestExecutionMixin

ROOT = Path(__file__).resolve().parents[2]


class _DummyService(BacktestExecutionMixin):
    def __init__(self) -> None:
        self.store = None

    def _runtime(self):
        return SimpleNamespace()


def test_main_board_nine_percent_is_not_a_limit() -> None:
    policy = PriceLimitPolicy(enabled=True)
    assert blocked_by_price_limit(1, 10.0, 10.90, policy, "600000") is False
    assert blocked_by_price_limit(1, 10.0, 10.99, policy, "600000") is False
    assert blocked_by_price_limit(1, 10.0, 11.00, policy, "600000") is True


def test_icir_pvalue_uses_t_statistic_not_icir_as_z() -> None:
    p_value = p_value_from_icir(0.5, 252)
    assert 0.0 < p_value < 1e-6


def test_single_asset_order_value_cap_is_enforced() -> None:
    bars = [
        {
            "date": f"2026-01-{day:02d}",
            "open": 10.0,
            "high": 10.0,
            "low": 10.0,
            "close": 10.0,
            "volume": 1000,
        }
        for day in (1, 2, 3)
    ]
    policy = CostPolicy(
        fee_rate=0.0,
        slippage_rate=0.0,
        max_order_value_pct=0.1,
        enforce_max_order_value=True,
    )
    _, trades = run_next_open(
        bars,
        [1, 0, 0],
        policy,
        ExecutionPolicy(timing="next_open", max_wait_bars=2),
        100000.0,
        code="600000",
    )
    assert trades
    assert trades[0]["shares"] * trades[0]["price"] <= 10000.0 + 1e-9


def test_single_asset_service_rejects_next_close_instead_of_downgrading() -> None:
    with pytest.raises(ConfigurationError, match="next_close"):
        _DummyService()._run_v2(
            [],
            "ma_cross",
            {},
            100000.0,
            0.0,
            0.0,
            {"engine_version": "next_close"},
            "run-1",
        )


def test_public_registration_cannot_self_assign_role() -> None:
    source = (
        ROOT / "dashboard" / "backend" / "app" / "api" / "v1" / "endpoints" / "auth.py"
    ).read_text(encoding="utf-8")
    assert "role=UserRole.VIEWER" in source
    assert "role=user_data.role" not in source


def test_anchor_sink_does_not_own_network_transport() -> None:
    source = (ROOT / "quant" / "ledger" / "anchor_sinks.py").read_text(encoding="utf-8")
    assert "urlopen" not in source
    assert "urllib" not in source


def test_bars_sha256_is_single_authoritative_form() -> None:
    bars = [
        {
            "date": "2026-01-05",
            "open": 10.0,
            "high": 10.5,
            "low": 9.8,
            "close": 10.2,
            "volume": 1000,
        }
    ]
    assert canonical_bars_sha256(bars) == service_bars_sha256(bars)
    assert canonical_bars_sha256(bars) == provenance_bars_sha256(bars)


def test_environment_hash_and_code_commit_are_non_empty() -> None:
    assert len(environment_hash()) == 64
    assert code_commit()


def test_snapshot_checksum_v2_covers_relative_path(tmp_path) -> None:
    root = tmp_path / "snapshot"
    (root / "market").mkdir(parents=True)
    original = root / "market" / "one.txt"
    original.write_text("SAME", encoding="utf-8")
    first = SnapshotManager._compute_directory_checksum(root, version=2)
    original.rename(root / "market" / "renamed.txt")
    second = SnapshotManager._compute_directory_checksum(root, version=2)
    assert first != second


def test_execution_timing_adapter_uses_authoritative_policy() -> None:
    adapter = ExecutionAdapterTiming(timing="next_close", max_wait_bars=5)
    policy = adapter.to_policy()
    assert policy.timing is PolicyExecutionTiming.NEXT_CLOSE
    assert policy.max_wait_bars == 5
