"""Offline contracts for the attribution report CLI."""
from __future__ import annotations

import pytest

from quant.backtest import report_cli

VALID_RUN_ID = "20240102030405_a1b2c3"


def test_validate_run_id_accepts_json_suffix_and_rejects_invalid_ids() -> None:
    assert report_cli._validate_run_id(f"{VALID_RUN_ID}.json") == VALID_RUN_ID
    with pytest.raises(ValueError, match="run_id"):
        report_cli._validate_run_id("not-a-run-id")


def test_parse_args_exposes_report_output_options() -> None:
    args = report_cli._parse_args(
        [
            VALID_RUN_ID,
            "--output",
            "report.pdf",
            "--symbol",
            "sh600519",
            "--strategy",
            "dual-ma",
            "--include-daily",
            "--no-chart",
        ]
    )
    assert args.run_id == VALID_RUN_ID
    assert args.output == "report.pdf"
    assert args.symbol == "sh600519"
    assert args.strategy == "dual-ma"
    assert args.include_daily is True
    assert args.no_chart is True


def test_load_run_blocks_path_traversal_and_missing_run(capsys) -> None:
    assert report_cli._load_run(f"{VALID_RUN_ID}/../../secret") == (None, 2)
    assert "路径穿越" in capsys.readouterr().err

    assert report_cli._load_run(VALID_RUN_ID) == (None, 1)
    assert "run 不存在" in capsys.readouterr().err


def test_build_result_single_symbol_uses_plain_report() -> None:
    run = {
        "start": "2024-01-01",
        "end": "2024-12-31",
        "metrics": {
            "total_return": 10.0,
            "benchmark_return": 4.0,
            "info_ratio": 1.2,
            "tracking_error": 0.03,
        },
    }
    result = report_cli._build_result(run, "sh600519")
    assert result["cumulative"]["portfolio_return"] == pytest.approx(0.10)
    assert result["cumulative"]["active"] == pytest.approx(0.06)
    assert result["sector_summary"] == {}


def test_build_result_multi_symbol_uses_brinson_engine() -> None:
    run = {
        "positions": {"2026-01-05": {"BK1": 1, "BK2": 1}},
        "prices": {"2026-01-05": {"BK1": 2.0, "BK2": 1.0}},
        "benchmark_weights": {"2026-01-05": {"BK1": 0.5, "BK2": 0.5}},
        "sector_returns_portfolio": {
            "2026-01-05": {"BK1": 0.02, "BK2": -0.01}
        },
        "sector_returns_benchmark": {"2026-01-05": {"BK1": 0.01, "BK2": 0.0}},
    }
    result = report_cli._build_result(run, "portfolio")
    assert result.cumulative_active == pytest.approx(0.005)


def test_write_pdf_reports_import_and_render_failures(tmp_path, monkeypatch, capsys) -> None:
    out_path = tmp_path / "report.pdf"
    monkeypatch.setattr(
        report_cli,
        "generate_pdf",
        lambda *args, **kwargs: b"%PDF-test",
    )
    assert report_cli._write_pdf(
        {"cumulative": {}}, out_path, "sh600519", VALID_RUN_ID, "dual-ma", False
    ) == 0
    assert out_path.read_bytes() == b"%PDF-test"

    def raise_import_error(*args, **kwargs):
        raise ImportError("pdf dependency missing")

    monkeypatch.setattr(report_cli, "generate_pdf", raise_import_error)
    assert report_cli._write_pdf(
        {"cumulative": {}}, out_path, "sh600519", VALID_RUN_ID, "dual-ma", False
    ) == 2
    assert "pdf dependency missing" in capsys.readouterr().err

    def raise_render_error(*args, **kwargs):
        raise RuntimeError("render failed")

    monkeypatch.setattr(report_cli, "generate_pdf", raise_render_error)
    assert report_cli._write_pdf(
        {"cumulative": {}}, out_path, "sh600519", VALID_RUN_ID, "dual-ma", False
    ) == 3
    assert "PDF 生成失败" in capsys.readouterr().err


def test_write_markdown_reports_render_failure(tmp_path, monkeypatch, capsys) -> None:
    out_path = tmp_path / "report.md"

    def raise_render_error(*args, **kwargs):
        raise RuntimeError("markdown failed")

    monkeypatch.setattr(report_cli, "generate_markdown", raise_render_error)
    assert report_cli._write_markdown(
        {"cumulative": {}}, out_path, "sh600519", VALID_RUN_ID, "dual-ma", False, False
    ) == 3
    assert not out_path.exists()
    assert "Markdown 生成失败" in capsys.readouterr().err


def test_main_rejects_invalid_run_id_and_output(capsys) -> None:
    assert report_cli.main(["not-a-run-id"]) == 2
    assert "run_id 格式非法" in capsys.readouterr().err

    assert report_cli.main([VALID_RUN_ID, "--output", "report.txt"]) == 2
    assert "输出文件扩展名" in capsys.readouterr().err


def test_main_returns_loader_status(capsys) -> None:
    assert report_cli.main([VALID_RUN_ID]) == 1
    assert "run 不存在" in capsys.readouterr().err


def test_main_generates_single_symbol_markdown(tmp_path, monkeypatch, capsys) -> None:
    monkeypatch.chdir(tmp_path)
    run = {
        "symbol": "sh600519",
        "start": "2024-01-01",
        "end": "2024-12-31",
        "metrics": {"total_return": 10.0, "benchmark_return": 4.0},
    }
    monkeypatch.setattr(report_cli, "_load_run", lambda rid: (run, 0))
    out_path = tmp_path / "report.md"

    status = report_cli.main(
        [VALID_RUN_ID, "--output", str(out_path), "--no-chart"]
    )
    captured = capsys.readouterr()

    assert status == 0
    assert out_path.exists()
    assert "Markdown 已生成" in captured.out
    assert "sh600519" in out_path.read_text(encoding="utf-8")


def test_main_routes_pdf_output(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    run = {"symbol": "portfolio", "metrics": {"total_return": 1.0}}
    monkeypatch.setattr(report_cli, "_load_run", lambda rid: (run, 0))
    out_path = tmp_path / "report.pdf"

    def write_pdf(result, path, symbol, rid, strategy, enable_chart):
        path.write_bytes(b"pdf-routed")
        return 0

    monkeypatch.setattr(report_cli, "_write_pdf", write_pdf)
    assert report_cli.main(
        [VALID_RUN_ID, "--output", str(out_path), "--no-chart"]
    ) == 0
    assert out_path.read_bytes() == b"pdf-routed"


def test_main_reports_attribution_failure(tmp_path, monkeypatch, capsys) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        report_cli, "_load_run", lambda rid: ({"positions": {}}, 0)
    )

    def raise_failure(*args, **kwargs):
        raise RuntimeError("bad attribution input")

    monkeypatch.setattr(report_cli, "_build_result", raise_failure)
    out_path = tmp_path / "report.md"
    assert report_cli.main([VALID_RUN_ID, "--output", str(out_path)]) == 1
    assert "归因计算失败" in capsys.readouterr().err
