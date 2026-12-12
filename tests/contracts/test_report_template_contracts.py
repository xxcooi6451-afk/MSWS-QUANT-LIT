"""Focused contracts for the attribution report template engine."""

from __future__ import annotations

import html
import sys
from pathlib import Path

import pytest

import quant.backtest.report_template as report_template


class _ResultObject:
    def __init__(self, value: str) -> None:
        self._value = value

    def to_dict(self) -> dict[str, object]:
        return {"value": self._value}


class _BadFloat:
    def __float__(self) -> float:
        raise RuntimeError("boom")


def _two_day_result() -> dict[str, object]:
    return {
        "cumulative": {
            "portfolio_return": 0.02,
            "benchmark_return": 0.01,
            "active": 0.01,
        },
        "info_ratio": 1.0,
        "sector_summary": {},
        "per_day": [
            {
                "date": "2024-01-01",
                "allocation": 0.001,
                "selection": 0.002,
                "interaction": 0.0,
                "active_return": 0.003,
            },
            {
                "date": "2024-01-02",
                "allocation": -0.001,
                "selection": 0.001,
                "interaction": 0.0,
                "active_return": 0.0,
            },
        ],
        "start_date": "2024-01-01",
        "end_date": "2024-01-02",
    }


def test_result_object_with_to_dict_is_rendered() -> None:
    out = report_template.render_template(
        "{{ attr.value }}",
        _ResultObject("from-object"),
        enable_chart=False,
    )
    assert out == "from-object"


def test_template_helpers_handle_percent_and_text_boundaries() -> None:
    out = report_template.render_template(
        "{{ helpers.fmt_pct(negative) }}|{{ helpers.fmt_pct(invalid) }}",
        {},
        enable_chart=False,
        extra_context={"negative": -0.1234, "invalid": "not-a-number"},
    )
    assert out == "-12.34%|—"

    assert report_template._safe_text(None) == ""
    assert report_template._safe_text("abcdef", max_len=3) == "abc"
    assert report_template._safe_html(None) == ""
    assert report_template._safe_html(
        '<a href="x">&\'', max_len=20
    ) == html.escape('<a href="x">&\'', quote=True)
    assert report_template._safe_html("A" * 30, max_len=5) == "AAAAA"


def test_two_day_result_renders_cumulative_and_timeline_charts() -> None:
    out = report_template.render_template(
        "{{ charts.cumulative_svg|safe }}|{{ charts.timeline_svg|safe }}",
        _two_day_result(),
        enable_chart=True,
    )
    assert "<img" in out
    assert report_template._SVG_DATA_PREFIX in out
    assert "图表不可用" not in out


def test_missing_chart_dependency_falls_back_to_placeholder(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "quant.backtest.report", None)
    out = report_template.render_template(
        "{{ charts.cumulative_svg }}",
        {},
        enable_chart=True,
    )
    assert "图表不可用" in out


def test_missing_jinja2_dependency_is_reported(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "jinja2", None)
    with pytest.raises(ImportError, match="Jinja2"):
        report_template.render_template("{{ symbol }}", {}, enable_chart=False)


def test_render_failure_is_translated_to_value_error() -> None:
    with pytest.raises(ValueError, match="模板渲染失败"):
        report_template.render_template(
            "{{ helpers.fmt_pct(value) }}",
            {},
            enable_chart=False,
            extra_context={"value": _BadFloat()},
        )


def test_template_file_load_and_render_round_trip(tmp_path: Path) -> None:
    path = tmp_path / "template.md.j2"
    path.write_text("Symbol: {{ symbol }}|Run: {{ run_id }}", encoding="utf-8")

    assert report_template.load_template(path) == "Symbol: {{ symbol }}|Run: {{ run_id }}"
    out = report_template.render_template_file(
        path,
        {},
        symbol="sh600519",
        run_id="run-1",
        enable_chart=False,
    )
    assert out == "Symbol: sh600519|Run: run-1"


def test_template_file_missing_and_size_limit_are_rejected(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    missing = tmp_path / "missing.md.j2"
    with pytest.raises(FileNotFoundError):
        report_template.load_template(missing)

    monkeypatch.setattr(report_template, "_MAX_TEMPLATE_SIZE", 4)
    oversized = tmp_path / "oversized.md.j2"
    oversized.write_text("12345", encoding="utf-8")
    with pytest.raises(ValueError, match="5 bytes"):
        report_template.load_template(oversized)
