"""Plan 3.5 finding F3: disclose the effective A-share trading rules."""
from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from quant.backtest.report_backtest import generate_backtest_markdown
from quant.backtest.trading_rules import (
    attach_trading_rules,
    collect_trading_rules,
    render_trading_rules,
    rules_hash,
)


def _run(**overrides) -> dict:
    run = {
        "id": "R1",
        "symbol": "600519",
        "strategy": "ma_cross",
        "start": "2026-01-01",
        "end": "2026-02-01",
        "engine_version": "v2",
        "created": "2026-11-13T10:00:00",
    }
    run.update(overrides)
    return run


def test_defaults_match_the_a_share_engine_defaults():
    rules = collect_trading_rules()

    assert rules["price_limit"]["enabled"] is True
    assert rules["price_limit"]["upper_pct"] == pytest.approx(0.10)
    assert rules["price_limit"]["star_market_pct"] == pytest.approx(0.20)
    assert rules["price_limit"]["bse_pct"] == pytest.approx(0.30)
    # The engine primitive defaults T+1 OFF (quant/policies.py) — disclose it.
    assert rules["t_plus"]["enforce_t1"] is False
    assert rules["fees"]["commission_bps"] == pytest.approx(2.5)
    assert rules["fees"]["min_commission"] == pytest.approx(5.0)
    assert rules["fees"]["stamp_duty_bps"] == pytest.approx(5.0)
    assert rules["fees"]["stamp_duty_sell_only"] is True
    assert rules["fees"]["transfer_fee_bps"] == pytest.approx(0.1)
    assert rules["lot_size"]["shares"] == 100
    assert rules["price_limit"]["source"] == "default"
    assert rules["t_plus"]["source"] == "default"


def test_run_overrides_are_used_and_marked_as_such():
    rules = collect_trading_rules(
        _run(
            price_limit={"enabled": False},
            enforce_t1=True,
            lot_size=200,
        )
    )
    assert rules["price_limit"]["enabled"] is False
    assert rules["price_limit"]["source"] == "run"
    assert rules["t_plus"]["enforce_t1"] is True
    assert rules["t_plus"]["source"] == "run"
    assert rules["lot_size"]["shares"] == 200
    assert rules["lot_size"]["source"] == "run"


def test_etf_fee_model_drops_stamp_duty():
    rules = collect_trading_rules(_run(fee_model={"asset_type": "etf"}))
    assert rules["fees"]["asset_type"] == "etf"
    assert rules["fees"]["stamp_duty_bps"] == pytest.approx(0.0)
    assert rules["fees"]["source"] == "run"


def test_config_overrides_are_marked_as_config():
    rules = collect_trading_rules({}, config={"enforce_t1": True})
    assert rules["t_plus"]["enforce_t1"] is True
    assert rules["t_plus"]["source"] == "config"


def test_rules_hash_is_stable_and_sensitive():
    rules = collect_trading_rules()
    assert rules_hash(rules) == rules_hash(collect_trading_rules())
    assert rules_hash(rules) != rules_hash(collect_trading_rules(_run(enforce_t1=True)))


def test_attach_trading_rules_adds_snapshot_and_hash():
    enriched = attach_trading_rules(_run())
    assert "trading_rules" in enriched
    assert enriched["trading_rules_hash"] == rules_hash(enriched["trading_rules"])
    # the original run is not mutated
    original = _run()
    attach_trading_rules(original)
    assert "trading_rules" not in original


def test_render_warns_when_t_plus_is_not_enforced():
    warned = "\n".join(render_trading_rules(collect_trading_rules()))
    assert "T+1 未强制" in warned

    enforced = "\n".join(
        render_trading_rules(collect_trading_rules(_run(enforce_t1=True)))
    )
    assert "T+1 未强制" not in enforced
    assert "强制（当日买入不可卖出）" in enforced


def test_markdown_report_discloses_the_rules():
    markdown = generate_backtest_markdown(_run())
    assert "## 交易规则口径" in markdown
    assert "涨跌停" in markdown
    assert "印花税" in markdown
    assert "规则指纹" in markdown


def test_markdown_report_uses_a_recorded_snapshot():
    enriched = attach_trading_rules(_run(enforce_t1=True, lot_size=200))
    markdown = generate_backtest_markdown(enriched)
    assert enriched["trading_rules_hash"][:12] in markdown
    assert "200 股" in markdown


def test_run_payload_records_the_rules():
    """The stored run payload carries the rules so reports can disclose them."""
    from quant.run_service import submit_run
    from quant.store.run_store import RunStore, load_payload

    work = Path(__file__).resolve().parent / "_trading_rules_tmp"
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    try:
        store = RunStore(str(work / "runs.db"))
        bars = [
            {
                "date": f"2026-01-{index + 1:02d}",
                "open": 10.0 + index,
                "high": 11.0 + index,
                "low": 9.0 + index,
                "close": 10.0 + index,
                "volume": 1000.0,
            }
            for index in range(30)
        ]
        rules = collect_trading_rules(_run(enforce_t1=True))
        meta = {
            "strategy_id": "ma_cross",
            "dataset_sha256": "deadbeef",
            "parameter_hash": "p",
            "trading_rules": rules,
            "trading_rules_hash": rules_hash(rules),
        }
        run_id = submit_run(
            store,
            {
                "cash": 100000,
                "fee_rate": 0.0003,
                "slippage_rate": 0.001,
                "strategy_type": "ma_cross",
                "execution_timing": "next_open",
                "params": {"short": 5, "long": 10},
            },
            bars,
            meta,
            signals_impl=lambda closes, short, long_: [0] * len(closes),
        )
        payload = load_payload(store.db_path, run_id)
        assert payload["trading_rules"]["t_plus"]["enforce_t1"] is True
        assert payload["trading_rules_hash"] == rules_hash(rules)
    finally:
        shutil.rmtree(work, ignore_errors=True)


# -- branches not reachable through the public API ---------------------------


def test_lookup_skips_non_mapping_containers():
    """``_lookup`` is defensive against callers passing a non-mapping."""
    from quant.backtest.trading_rules import _lookup

    assert _lookup("not-a-mapping", {"enforce_t1": True}, "enforce_t1") == (
        True, "config",
    )
    assert _lookup({}, {"enforce_t1": False}, "enforce_t1") == (False, "config")


def test_boolean_price_limit_override_toggles_enabled():
    enabled = collect_trading_rules(_run(price_limit=False))
    assert enabled["price_limit"]["enabled"] is False
    assert enabled["price_limit"]["source"] == "run"

    still_defaults = collect_trading_rules(_run(price_limit={"upper_pct": 0.05}))
    assert still_defaults["price_limit"]["enabled"] is True
    assert still_defaults["price_limit"]["upper_pct"] == pytest.approx(0.05)


def test_reported_fee_is_shown_in_the_report():
    rules = collect_trading_rules(_run(fee=0.0003))
    assert rules["fees"]["reported_fee"] == pytest.approx(0.0003)
    assert "报告费率字段" in "\n".join(render_trading_rules(rules))
