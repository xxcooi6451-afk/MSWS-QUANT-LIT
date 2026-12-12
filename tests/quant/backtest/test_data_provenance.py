"""Plan 3.5 finding F2: record and disclose where the backtest data came from."""
from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from quant.backtest.data_provenance import (
    attach_data_provenance,
    bars_sha256,
    collect_data_provenance,
    cross_check_verdict,
    load_cross_check,
    provenance_hash,
    render_data_provenance,
)
from quant.backtest.report_backtest import generate_backtest_markdown


def _bars(count: int = 3, symbol: str | None = "600519") -> list[dict]:
    bars = []
    for index in range(count):
        bar = {
            "date": f"2026-01-{index + 1:02d}",
            "open": 10.0 + index,
            "high": 11.0 + index,
            "low": 9.0 + index,
            "close": 10.0 + index,
            "volume": 1000.0 + index,
        }
        if symbol:
            bar["code"] = symbol
        bars.append(bar)
    return bars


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


def test_collect_captures_shape_and_fingerprint():
    provenance = collect_data_provenance(
        _bars(),
        provider="akshare",
        snapshot_id="SNAP-1",
        fetched_at="2026-11-13T09:30:00",
    )
    assert provenance["provider"] == "akshare"
    assert provenance["snapshot_id"] == "SNAP-1"
    assert provenance["fetched_at"] == "2026-11-13T09:30:00"
    assert provenance["row_count"] == 3
    assert provenance["symbols"] == ["600519"]
    assert provenance["first_date"] == "2026-01-01"
    assert provenance["last_date"] == "2026-01-03"
    assert provenance["dataset_sha256"] == bars_sha256(_bars())
    assert provenance["cross_checked"] is None


def test_empty_bars_still_produce_a_valid_snapshot():
    provenance = collect_data_provenance(None)
    assert provenance["row_count"] == 0
    assert provenance["first_date"] is None
    assert provenance["symbols"] == []
    assert provenance["dataset_sha256"] == ""


def test_content_hash_is_stable_and_sensitive():
    assert bars_sha256(_bars()) == bars_sha256(_bars())
    changed = _bars()
    changed[0]["close"] += 1.0
    assert bars_sha256(changed) != bars_sha256(_bars())


def test_explicit_dataset_hash_wins_over_recomputation():
    provenance = collect_data_provenance(_bars(), dataset_sha256="given")
    assert provenance["dataset_sha256"] == "given"


def test_provenance_hash_is_stable_and_sensitive():
    base = collect_data_provenance(_bars(), provider="akshare")
    assert provenance_hash(base) == provenance_hash(dict(base))
    other = collect_data_provenance(_bars(), provider="tushare")
    assert provenance_hash(base) != provenance_hash(other)


def test_attach_does_not_mutate_the_input_run():
    run = _run()
    enriched = attach_data_provenance(run, collect_data_provenance(_bars()))
    assert enriched["data_provenance_hash"] == provenance_hash(
        enriched["data_provenance"]
    )
    assert "data_provenance" not in run


@pytest.mark.parametrize(
    ("cross", "expected"),
    [(None, "未做多源比对"), (True, "已通过多源比对"), (False, "多源比对不一致")],
)
def test_render_reports_the_cross_check_verdict(cross, expected):
    provenance = collect_data_provenance(_bars(), cross_checked=cross)
    text = "\n".join(render_data_provenance(provenance))
    assert expected in text


def test_render_includes_the_cross_check_report_path():
    provenance = collect_data_provenance(
        _bars(), cross_checked=True, cross_check_report="logs/inspection/20261113.json"
    )
    text = "\n".join(render_data_provenance(provenance))
    assert "logs/inspection/20261113.json" in text


def test_markdown_report_discloses_provenance():
    enriched = attach_data_provenance(
        _run(), collect_data_provenance(_bars(), provider="akshare")
    )
    markdown = generate_backtest_markdown(enriched)
    assert "## 数据来源" in markdown
    assert "akshare" in markdown
    assert "数据指纹" in markdown


def test_markdown_report_flags_legacy_runs_without_provenance():
    markdown = generate_backtest_markdown(_run())
    assert "未记录数据来源（旧 run）" in markdown


def test_run_payload_records_provenance():
    from quant.run_service import submit_run
    from quant.store.run_store import RunStore, load_payload

    work = Path(__file__).resolve().parent / "_provenance_tmp"
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    try:
        store = RunStore(str(work / "runs.db"))
        bars = _bars(30, symbol=None)
        provenance = collect_data_provenance(bars, provider="akshare")
        meta = {
            "strategy_id": "ma_cross",
            "dataset_sha256": provenance["dataset_sha256"],
            "data_provenance": provenance,
            "data_provenance_hash": provenance_hash(provenance),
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
        assert payload["data_provenance"]["provider"] == "akshare"
        assert payload["data_provenance_hash"] == provenance_hash(provenance)
    finally:
        shutil.rmtree(work, ignore_errors=True)


# -- inspection report -> provenance (closing the F2 loop) -------------------


@pytest.mark.parametrize(
    ("status", "expected"),
    [("OK", True), ("ok", True), ("WARNING", False), ("ERROR", False),
     ("", False), (None, False)],
)
def test_cross_check_verdict_mapping(status, expected):
    assert cross_check_verdict(status) is expected


def _write_report(directory: Path, worst_status: str) -> Path:
    report = directory / "inspection.json"
    report.write_text(
        f'{{"worst_status": "{worst_status}", "cases": []}}', encoding="utf-8"
    )
    return report


def test_load_cross_check_reads_the_report():
    work = Path(__file__).resolve().parent / "_provenance_report_tmp"
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    try:
        ok = load_cross_check(_write_report(work, "OK"))
        assert ok["cross_checked"] is True
        assert ok["worst_status"] == "OK"
        assert ok["cross_check_report"].endswith("inspection.json")

        warn = load_cross_check(_write_report(work, "WARNING"))
        assert warn["cross_checked"] is False
    finally:
        shutil.rmtree(work, ignore_errors=True)


def test_load_cross_check_tolerates_missing_and_corrupt_reports():
    work = Path(__file__).resolve().parent / "_provenance_bad_tmp"
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    try:
        missing = load_cross_check(work / "nope.json")
        assert missing["cross_checked"] is None

        corrupt = work / "corrupt.json"
        corrupt.write_text("{not json", encoding="utf-8")
        assert load_cross_check(corrupt)["cross_checked"] is None
    finally:
        shutil.rmtree(work, ignore_errors=True)


def test_collect_fills_cross_check_from_the_inspection_report():
    work = Path(__file__).resolve().parent / "_provenance_fill_tmp"
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    try:
        report = _write_report(work, "OK")
        provenance = collect_data_provenance(_bars(), inspection_report=report)
        assert provenance["cross_checked"] is True
        assert provenance["cross_check_report"] == str(report)

        # explicit arguments win over the report
        forced = collect_data_provenance(
            _bars(), inspection_report=report, cross_checked=False,
            cross_check_report="manual.json",
        )
        assert forced["cross_checked"] is False
        assert forced["cross_check_report"] == "manual.json"
    finally:
        shutil.rmtree(work, ignore_errors=True)
