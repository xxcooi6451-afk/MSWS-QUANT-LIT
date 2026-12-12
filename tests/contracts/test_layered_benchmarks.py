from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BENCHMARK_FILE = (
    ROOT
    / "tests"
    / "stress"
    / "benchmarks"
    / "test_report_sector_layers.py"
)

REQUIRED_TESTS = {
    "test_bench_report_extract_chart_data_5000_days",
    "test_bench_report_markdown_5000_days",
    "test_bench_report_html_5000_days",
    "test_bench_n_pattern_1000_bars",
    "test_bench_sector_rankings_30_sectors",
    "test_bench_hotspot_html_50_rows",
}

REQUIRED_LAYERS = {
    "_extract_chart_data",
    "generate_markdown",
    "generate_html",
    "detect_two_leg_n_pattern",
    "analyze_sector_rankings",
    "render_hotspot_html",
}


def _source() -> str:
    assert BENCHMARK_FILE.is_file(), f"missing benchmark file: {BENCHMARK_FILE}"
    return BENCHMARK_FILE.read_text(encoding="utf-8")


def test_layered_benchmark_file_exists() -> None:
    assert BENCHMARK_FILE.is_file()


def test_layered_benchmark_covers_report_and_sector_layers() -> None:
    source = _source()
    tree = ast.parse(source)

    test_names = {
        node.name
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and node.name.startswith("test_")
    }
    assert test_names >= REQUIRED_TESTS
    for layer in REQUIRED_LAYERS:
        assert layer in source, f"benchmark does not cover layer: {layer}"


def test_layered_benchmark_uses_pytest_benchmark_pedantic() -> None:
    source = _source()

    assert "pytest.mark.benchmark" in source
    assert source.count("benchmark.pedantic") >= len(REQUIRED_TESTS)
    assert "rounds=" in source
