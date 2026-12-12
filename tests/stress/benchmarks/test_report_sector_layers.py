"""Layered performance baselines for report and sector-analysis modules."""
from __future__ import annotations

import json
from datetime import date, timedelta
from pathlib import Path

import pytest

from quant.backtest.report_common import _extract_chart_data
from quant.backtest.report_html import generate_html
from quant.backtest.report_markdown import generate_markdown
from quant.sector.n_pattern_analyzer import (
    ConceptLeader,
    HotspotAnalysisResult,
    HotspotSector,
    RareLeader,
    SectorBreakout,
    analyze_sector_rankings,
    detect_two_leg_n_pattern,
    render_hotspot_html,
)

pytestmark = [
    pytest.mark.stress,
    pytest.mark.performance,
    pytest.mark.benchmark,
]


def _date(index: int, start: date = date(2024, 1, 1)) -> str:
    return (start + timedelta(days=index)).isoformat()


def _daily_return(index: int) -> float:
    values = [0.001, 0.002, -0.001, 0.0015, -0.0025]
    return values[index % len(values)]


def _make_report_data(days: int = 5000, sectors: int = 50) -> dict:
    per_day = [
        {
            "date": _date(index),
            "allocation": _daily_return(index),
            "selection": _daily_return(index + 1),
            "interaction": _daily_return(index + 2),
            "active_return": _daily_return(index + 3),
            "portfolio_return": _daily_return(index + 4),
            "benchmark_return": _daily_return(index + 5),
        }
        for index in range(days)
    ]
    sector_summary = {
        f"sector-{index:03d}": {
            "allocation": (index % 5 - 2) * 0.01,
            "selection": (index % 3 - 1) * 0.015,
            "interaction": (index % 2 - 0.5) * 0.005,
            "total": (index % 7 - 3) * 0.02,
            "avg_weight": 0.02 + index * 0.001,
            "benchmark_weight": 0.018 + index * 0.001,
        }
        for index in range(sectors)
    }
    return {
        "start_date": _date(0),
        "end_date": _date(days - 1),
        "per_day": per_day,
        "sector_summary": sector_summary,
        "cumulative": {
            "portfolio_return": 0.15,
            "benchmark_return": 0.10,
            "allocation": 0.03,
            "selection": 0.02,
            "interaction": -0.005,
            "active": 0.045,
        },
        "info_ratio": 0.85,
        "tracking_error": 0.06,
    }


def _n_pattern_pct(index: int) -> float:
    phase = index % 30
    if phase == 2:
        return 5.0
    if phase in (4, 5, 6):
        return -3.0
    if phase == 14:
        return 10.0
    return 0.2


def _make_n_pattern_bars(count: int = 1000) -> list[dict]:
    return [
        {
            "date": _date(index, start=date(2023, 1, 1)),
            "pct_change": _n_pattern_pct(index),
            "volume": 1_000_000,
            "turnover": 1.5,
        }
        for index in range(count)
    ]


@pytest.fixture
def sector_cache(tmp_path: Path) -> Path:
    sectors_dir = tmp_path / "sectors"
    cache_dir = sectors_dir / "history" / "_cache_kline"
    cache_dir.mkdir(parents=True)

    industry_items = []
    for sector_index in range(30):
        code = f"BK{sector_index:04d}"
        bars = {
            _date(index, start=date(2024, 1, 1)): [
                _n_pattern_pct(index),
                1_000_000,
                1.5,
            ]
            for index in range(200)
        }
        (cache_dir / f"{code}.json").write_text(
            json.dumps(bars), encoding="utf-8"
        )
        industry_items.append(
            {
                "code": code,
                "name": f"sector-{sector_index:04d}",
                "net_inflow": 1_000_000 * (sector_index + 1),
                "inflow_ratio": 0.1 * (sector_index + 1),
                "lead_stock": f"stock-{sector_index:04d}",
                "lead_pct": 1.0 + sector_index * 0.1,
            }
        )

    (sectors_dir / "industry_20260101.json").write_text(
        json.dumps({"items": industry_items}), encoding="utf-8"
    )
    return cache_dir


def _make_hotspot_result(rows: int = 50) -> HotspotAnalysisResult:
    hotspots = [
        HotspotSector(
            rank=index + 1,
            bk_code=f"BK{index:04d}",
            name=f"sector-{index:04d}",
            breakout_count=index + 1,
            avg_breakout_pct=1.0 + index * 0.1,
            avg_forward_3d=0.1 + index * 0.05,
            net_inflow=1_000_000 * (index + 1),
            inflow_ratio=0.5 + index * 0.1,
            lead_stock=f"stock-{index:04d}",
            lead_pct=2.0 + index * 0.1,
            hit_rate=0.4 + (index % 5) * 0.05,
        )
        for index in range(rows)
    ]
    concept_leaders = [
        ConceptLeader(
            concept_code=f"GN{index:04d}",
            concept_name=f"concept-{index:04d}",
            rank_by_inflow=index + 1,
            net_inflow=2_000_000 * (index + 1),
            inflow_ratio=1.0 + index * 0.2,
            top_stocks=[
                {"name": f"stock-{index:04d}", "net_inflow": 100_000}
                for _ in range(3)
            ],
        )
        for index in range(20)
    ]
    rare_leaders = [
        RareLeader(
            bk_code=f"BK{index:04d}",
            name=f"sector-{index:04d}",
            concept=f"concept-{index:04d}",
            net_inflow=1_000_000 * (index + 1),
            inflow_ratio=1.0 + index * 0.1,
            breakout_score=2.0 + index * 0.1,
            lead_stock=f"stock-{index:04d}",
            lead_pct=1.0 + index * 0.1,
            uniqueness_score=1.0 / (index + 1),
        )
        for index in range(20)
    ]
    breakouts = [
        SectorBreakout(
            bk_code=f"BK{index:04d}",
            name=f"sector-{index:04d}",
            date=_date(index, start=date(2025, 1, 1)),
            breakout_pct=2.0 + index * 0.1,
            pullback_depth=3.0 + index * 0.1,
            forward_1d=0.1,
            forward_3d=0.3,
            forward_5d=0.5,
            net_inflow=1_000_000 * (index + 1),
            inflow_ratio=0.5 + index * 0.1,
            lead_stock=f"stock-{index:04d}",
            lead_pct=1.0 + index * 0.1,
        )
        for index in range(100)
    ]
    return HotspotAnalysisResult(
        analysis_date="2026-01-01",
        hotspots=hotspots,
        concept_leaders=concept_leaders,
        rare_leaders=rare_leaders,
        all_breakouts=breakouts,
        config={"lookback": 20, "pullback_min": 2.0, "breakout_min": 1.0},
    )


def test_bench_report_extract_chart_data_5000_days(benchmark) -> None:
    data = _make_report_data()

    result = benchmark.pedantic(
        _extract_chart_data, args=(data,), rounds=5, iterations=1
    )

    assert len(result["dates"]) == 5000
    assert len(result["portfolio_series"]) == 5000
    assert len(result["benchmark_series"]) == 5000
    assert len(result["sectors"]) <= 15


def test_bench_report_markdown_5000_days(benchmark) -> None:
    data = _make_report_data()

    result = benchmark.pedantic(
        generate_markdown,
        args=(data,),
        kwargs={
            "symbol": "benchmark",
            "run_id": "bench-run",
            "strategy": "layer-baseline",
            "include_daily": True,
            "enable_chart": False,
        },
        rounds=3,
        iterations=1,
    )

    assert len(result.splitlines()) > 5005
    assert "Brinson-Fachler" in result


def test_bench_report_html_5000_days(benchmark) -> None:
    data = _make_report_data()

    result = benchmark.pedantic(
        generate_html,
        args=(data,),
        kwargs={
            "symbol": "benchmark",
            "run_id": "bench-run",
            "strategy": "layer-baseline",
            "enable_chart": False,
        },
        rounds=5,
        iterations=1,
    )

    assert result.startswith("<!DOCTYPE html>")
    assert "sector-049" in result


def test_bench_n_pattern_1000_bars(benchmark) -> None:
    bars = _make_n_pattern_bars(1000)

    result = benchmark.pedantic(
        detect_two_leg_n_pattern, args=(bars,), rounds=5, iterations=1
    )

    assert len(result) > 0
    assert all(signal.breakout_pct >= 1.0 for signal in result)


def test_bench_sector_rankings_30_sectors(benchmark, sector_cache: Path) -> None:
    def run() -> tuple[list[SectorBreakout], list[HotspotSector]]:
        return analyze_sector_rankings(sector_cache, top_n=20)

    breakouts, hotspots = benchmark.pedantic(run, rounds=3, iterations=1)

    assert len(breakouts) > 0
    assert len(hotspots) > 0
    assert len(hotspots) <= 20


def test_bench_hotspot_html_50_rows(benchmark, tmp_path: Path) -> None:
    result = _make_hotspot_result(50)
    output_path = tmp_path / "hotspot.html"

    path = benchmark.pedantic(
        render_hotspot_html,
        args=(result, output_path),
        rounds=5,
        iterations=1,
    )

    assert path == output_path
    assert output_path.stat().st_size > 1000
    assert "sector-0049" in output_path.read_text(encoding="utf-8")
