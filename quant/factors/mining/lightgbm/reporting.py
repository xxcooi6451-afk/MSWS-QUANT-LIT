"""Replayable research reports and fail-closed challenger rollout gates."""
from __future__ import annotations

import copy
import html
import json
from collections.abc import Mapping
from datetime import UTC, datetime
from io import BytesIO
from pathlib import Path
from typing import Any

from .benchmark import BenchmarkResult, prediction_frame

_REQUIRED_GATES = ("statistical", "net_value", "capacity", "resources", "operations")


def _render_html(manifest: Mapping[str, Any]) -> str:
    metric_rows = []
    for model, values in manifest["metrics"].items():
        metric_rows.append(
            "<tr>"
            f"<td>{html.escape(str(model))}</td>"
            f"<td>{float(values.get('rank_ic_mean', 0)):.6f}</td>"
            f"<td>{float(values.get('rank_icir', 0)):.6f}</td>"
            f"<td>{float(values.get('quantile_spread_mean', 0)):.6f}</td>"
            f"<td>{float(values.get('selection_turnover', 0)):.6f}</td>"
            f"<td>{float(values.get('estimated_net_quantile_spread', 0)):.6f}</td>"
            "</tr>"
        )
    backtest = html.escape(
        json.dumps(manifest["backtest"], ensure_ascii=False, indent=2)
    )
    fingerprint = html.escape(str(manifest.get("data_fingerprint", "")))
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<title>LightGBM challenger report</title>
<style>body{{font-family:Arial,sans-serif;margin:32px;color:#20242a}}
table{{border-collapse:collapse;width:100%}}
th,td{{border:1px solid #ccd2d8;padding:7px;text-align:right}}
th:first-child,td:first-child{{text-align:left}}
.notice{{padding:12px;background:#fff4ce;border:1px solid #d8a900}}
pre{{background:#f5f6f7;padding:16px;white-space:pre-wrap}}</style></head><body>
<h1>LightGBM challenger research report</h1>
<p class="notice">Research only. The 20-session paper observation and
promotion review are not complete.</p>
<p>Data fingerprint: <code>{fingerprint}</code></p>
<table><thead><tr><th>Model</th><th>RankIC</th><th>RankICIR</th>
<th>Gross spread</th><th>Turnover</th><th>Estimated net spread</th></tr></thead>
<tbody>{''.join(metric_rows)}</tbody></table>
<h2>Main-backtest results</h2><pre>{backtest}</pre>
<p>Estimated net spread is a cost approximation, not a substitute for
executed backtest results.</p>
</body></html>"""


def _reportlab_pdf(manifest: Mapping[str, Any]) -> bytes:
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.platypus import (
        Paragraph,
        Preformatted,
        SimpleDocTemplate,
        Spacer,
        Table,
        TableStyle,
    )

    styles = getSampleStyleSheet()
    story = [
        Paragraph("LightGBM challenger research report", styles["Title"]),
        Paragraph(
            "Research only. The 20-session paper observation and promotion "
            "review are not complete.",
            styles["BodyText"],
        ),
        Spacer(1, 12),
        Paragraph(
            "Data fingerprint: "
            + html.escape(str(manifest.get("data_fingerprint", ""))),
            styles["Code"],
        ),
        Spacer(1, 12),
    ]
    rows = [[
        "Model", "RankIC", "RankICIR", "Gross", "Turnover", "Net",
    ]]
    for model, values in manifest["metrics"].items():
        rows.append([
            str(model),
            f"{float(values.get('rank_ic_mean', 0)):.6f}",
            f"{float(values.get('rank_icir', 0)):.6f}",
            f"{float(values.get('quantile_spread_mean', 0)):.6f}",
            f"{float(values.get('selection_turnover', 0)):.6f}",
            f"{float(values.get('estimated_net_quantile_spread', 0)):.6f}",
        ])
    table = Table(rows, repeatRows=1)
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e9edf1")),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#ccd2d8")),
        ("ALIGN", (1, 1), (-1, -1), "RIGHT"),
        ("FONTSIZE", (0, 0), (-1, -1), 8),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
    ]))
    story.extend([
        table,
        Spacer(1, 16),
        Paragraph("Main-backtest results", styles["Heading2"]),
        Preformatted(
            json.dumps(manifest["backtest"], ensure_ascii=False, indent=2),
            styles["Code"],
            maxLineLength=88,
        ),
        Spacer(1, 12),
        Paragraph(
            "Estimated net spread is a cost approximation, not a substitute "
            "for executed backtest results.",
            styles["BodyText"],
        ),
    ])
    buffer = BytesIO()
    document = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        title="LightGBM challenger research report",
    )
    document.build(story)
    return buffer.getvalue()


def _render_pdf(html_text: str, manifest: Mapping[str, Any]) -> bytes:
    try:
        from weasyprint import HTML
        return HTML(string=html_text).write_pdf()
    except (ImportError, OSError):
        try:
            return _reportlab_pdf(manifest)
        except ImportError as exc:
            raise ImportError(
                "PDF output requires WeasyPrint with its system libraries "
                "or ReportLab"
            ) from exc


def write_challenger_report(
    result: BenchmarkResult,
    output_dir: str | Path,
    *,
    backtest_results: Mapping[str, Mapping[str, Any]] | None = None,
    backtest_contract: Mapping[str, Any] | None = None,
    statistical_results: Mapping[str, Any] | None = None,
    rollout: Mapping[str, Any] | None = None,
    write_pdf: bool = False,
) -> dict[str, Any]:
    """Write the complete research bundle without implying rollout approval."""
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    if backtest_results:
        contract = dict(backtest_contract or {})
        if not str(contract.get("engine", "")).startswith("quant.backtest"):
            raise ValueError("backtest results must come from quant.backtest")
        if contract.get("enforce_t1") is not True:
            raise ValueError("backtest contract must explicitly enforce T+1")
        if contract.get("costs_included") is not True:
            raise ValueError("backtest contract must confirm costs are included")
    else:
        contract = dict(backtest_contract or {})
    rollout_state = {
        "mode": "paper",
        "status": "pending",
        "observed_trading_days": 0,
        "required_trading_days": 20,
        "live_trading": False,
        "gates": {},
    }
    if rollout:
        rollout_state.update(dict(rollout))
    manifest = {
        "schema_version": 1,
        "created_at": datetime.now(UTC).isoformat(),
        **copy.deepcopy(result.manifest),
        "metrics": copy.deepcopy(result.metrics),
        "backtest": copy.deepcopy(dict(backtest_results or {})),
        "backtest_contract": contract,
        "statistical_validation": copy.deepcopy(
            dict(statistical_results or {"status": "UNKNOWN"})
        ),
        "rollout": rollout_state,
    }
    manifest_path = root / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, default=str) + "\n",
        encoding="utf-8",
    )
    prediction_paths = {}
    for model in result.predictions:
        path = root / f"predictions_{model}.csv"
        prediction_frame(result, model).to_csv(path, index=False)
        prediction_paths[model] = path

    html_text = _render_html(manifest)
    html_path = root / "report.html"
    html_path.write_text(html_text, encoding="utf-8")
    outputs: dict[str, Any] = {
        "manifest": manifest_path,
        "html": html_path,
        "predictions": prediction_paths,
    }
    if write_pdf:
        pdf_path = root / "report.pdf"
        pdf_path.write_bytes(_render_pdf(html_text, manifest))
        outputs["pdf"] = pdf_path
    return outputs


def evaluate_promotion_gate(manifest: Mapping[str, Any]) -> dict[str, Any]:
    """Return eligibility only after observation and all business gates pass."""
    rollout = manifest.get("rollout", {})
    observed = int(rollout.get("observed_trading_days", 0) or 0)
    required = max(20, int(rollout.get("required_trading_days", 20) or 20))
    reasons = []
    if observed < required:
        reasons.append(
            f"paper observation is incomplete: {observed}/{required} sessions"
        )
    gates = rollout.get("gates") or {}
    reasons.extend(
        f"gate {name} has not passed"
        for name in _REQUIRED_GATES
        if gates.get(name) is not True
    )
    return {"eligible": not reasons, "reasons": reasons}


__all__ = ["evaluate_promotion_gate", "write_challenger_report"]
