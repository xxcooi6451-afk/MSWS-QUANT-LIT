"""PDF rendering layer for Brinson attribution reports."""
from __future__ import annotations

import datetime
import io
from typing import Any

from quant.backtest.report_common import (
    _CHARTS_AVAILABLE,
    _extract_chart_data,
    _fmt_pct,
    _result_to_dict,
    _safe_text,
    chart_cumulative_attribution,
    chart_return_timeline,
)
from quant.backtest.report_html import generate_html


def _try_import_markdown() -> bool:
    try:
        import markdown  # noqa: F401
    except ImportError:
        return False
    else:
        return True


def _try_import_weasyprint() -> bool:
    try:
        import weasyprint  # noqa: F401
    except (ImportError, OSError):
        return False
    else:
        return True


def _try_import_reportlab() -> bool:
    try:
        import reportlab  # noqa: F401
    except ImportError:
        return False
    else:
        return True


def generate_pdf(result: dict[str, Any] | object,
                 *,
                 symbol: str = "?",
                 run_id: str = "?",
                 strategy: str = "?",
                 enable_chart: bool = True) -> bytes:
    """Generate a PDF report, preferring weasyprint over reportlab."""
    html = generate_html(
        result,
        symbol=symbol,
        run_id=run_id,
        strategy=strategy,
        enable_chart=enable_chart,
    )

    if _try_import_weasyprint():
        from weasyprint import HTML as WP_HTML

        buf = io.BytesIO()
        WP_HTML(string=html).write_pdf(buf)
        return buf.getvalue()

    if _try_import_reportlab():
        return _reportlab_pdf(
            result,
            symbol=symbol,
            run_id=run_id,
            strategy=strategy,
            enable_chart=enable_chart,
        )

    raise ImportError(
        "PDF 生成需要 weasyprint（推荐）或 reportlab。"
        "安装：pip install weasyprint  或  pip install reportlab"
    )


def _pdf_styles() -> dict[str, Any]:
    from reportlab.lib import colors
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet

    sample_styles = getSampleStyleSheet()
    return {
        "title": ParagraphStyle(
            "Title",
            fontSize=16,
            spaceAfter=6,
            fontName="Helvetica-Bold",
            textColor=colors.HexColor("#2a3580"),
        ),
        "h2": ParagraphStyle(
            "H2",
            fontSize=12,
            spaceAfter=4,
            spaceBefore=10,
            fontName="Helvetica-Bold",
            textColor=colors.HexColor("#2a3580"),
        ),
        "body": sample_styles["Normal"],
        "footer": ParagraphStyle(
            "Footer",
            fontSize=8,
            textColor=colors.grey,
        ),
    }


def _pdf_intro_story(attr: dict[str, Any], symbol: str, run_id: str,
                     strategy: str, styles: dict[str, Any]) -> list[Any]:
    from reportlab.lib.units import mm
    from reportlab.platypus import Paragraph, Spacer

    now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    return [
        Paragraph("Brinson-Fachler Attribution Report", styles["title"]),
        Paragraph(
            f"标的: {symbol} · 策略: {strategy} · Run: {run_id}",
            styles["body"],
        ),
        Paragraph(
            f"区间: {attr.get('start_date', '?')} ~ {attr.get('end_date', '?')}",
            styles["body"],
        ),
        Paragraph(f"生成: {now}", styles["body"]),
        Spacer(1, 8 * mm),
    ]


def _pdf_metric_table(rows: list[Any], widths: tuple[Any, ...]) -> Any:
    from reportlab.lib import colors
    from reportlab.platypus import Table, TableStyle

    return Table(
        rows,
        colWidths=list(widths),
        style=TableStyle([
            ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
            ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#f0f4ff")),
            ("FONTNAME", (1, 0), (1, -1), "Helvetica-Bold"),
        ]),
    )


def _pdf_metrics_story(cum: dict[str, Any], attr: dict[str, Any],
                       styles: dict[str, Any]) -> list[Any]:
    from reportlab.lib.units import mm
    from reportlab.platypus import Paragraph, Spacer

    width = (80 * mm, 60 * mm)
    return [
        Paragraph("累计收益", styles["h2"]),
        _pdf_metric_table([
            ["组合累计收益", _fmt_pct(cum.get("portfolio_return", 0))],
            ["基准累计收益", _fmt_pct(cum.get("benchmark_return", 0))],
            ["总超额 (Active)", _fmt_pct(cum.get("active", 0))],
        ], width),
        Spacer(1, 6 * mm),
        Paragraph("Brinson 三因子", styles["h2"]),
        _pdf_metric_table([
            ["配置效应 (Allocation)", _fmt_pct(cum.get("allocation", 0))],
            ["选择效应 (Selection)", _fmt_pct(cum.get("selection", 0))],
            ["交叉效应 (Interaction)", _fmt_pct(cum.get("interaction", 0))],
            ["合计 Active", _fmt_pct(cum.get("active", 0))],
        ], width),
        Spacer(1, 6 * mm),
        Paragraph("风险指标", styles["h2"]),
        _pdf_metric_table([
            ["年化信息比率 (IR)", f"{attr.get('info_ratio', 0):.3f}"],
            ["年化跟踪误差", _fmt_pct(attr.get("tracking_error", 0))],
        ], width),
    ]


def _pdf_chart_story(attr: dict[str, Any], styles: dict[str, Any]) -> list[Any]:
    if not (_CHARTS_AVAILABLE and chart_cumulative_attribution is not None):
        return []

    chart_data = _extract_chart_data(attr)
    dates = chart_data["dates"]
    if len(dates) < 2:
        return []

    from reportlab.lib.units import mm
    from reportlab.platypus import Image, Paragraph, Spacer

    story = [Spacer(1, 6 * mm), Paragraph("可视化图表", styles["h2"])]
    for chart_bytes in (
        chart_cumulative_attribution(
            dates,
            chart_data["daily_alloc"],
            chart_data["daily_sel"],
            chart_data["daily_int"],
            output_format="png",
        ),
        chart_return_timeline(
            dates,
            chart_data["portfolio_series"],
            chart_data["benchmark_series"],
            chart_data["daily_active"],
            output_format="png",
        ),
    ):
        if chart_bytes:
            image_buffer = io.BytesIO(chart_bytes)
            story.append(Image(image_buffer, width=170 * mm, height=85 * mm))
    return story


def _pdf_sector_story(attr: dict[str, Any], styles: dict[str, Any]) -> list[Any]:
    sector_summary = attr.get("sector_summary", {})
    if not sector_summary:
        return []

    from reportlab.lib import colors
    from reportlab.lib.units import mm
    from reportlab.platypus import Paragraph, Spacer, Table, TableStyle

    data = [["行业", "配置", "选择", "交叉", "合计", "权重"]]
    for sector, values in sorted(
        sector_summary.items(),
        key=lambda kv: -abs(kv[1].get("total", 0)),
    )[:15]:
        data.append([
            _safe_text(sector, max_len=40),
            _fmt_pct(values.get("allocation", 0)),
            _fmt_pct(values.get("selection", 0)),
            _fmt_pct(values.get("interaction", 0)),
            _fmt_pct(values.get("total", 0)),
            _fmt_pct(values.get("avg_weight", 0)),
        ])

    widths = (40 * mm, 25 * mm, 25 * mm, 25 * mm, 25 * mm, 25 * mm)
    return [
        Spacer(1, 6 * mm),
        Paragraph("行业贡献", styles["h2"]),
        Table(
            data,
            colWidths=list(widths),
            style=TableStyle([
                ("FONTSIZE", (0, 0), (-1, 0), 9),
                ("FONTSIZE", (0, 1), (-1, -1), 8),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#2a3580")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1),
                 [colors.white, colors.HexColor("#f8f9fa")]),
            ]),
        ),
    ]


def _reportlab_pdf(result: dict[str, Any] | object,
                   symbol: str, run_id: str, strategy: str,
                   enable_chart: bool = True) -> bytes:
    """Generate a compact PDF directly with reportlab."""
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.units import mm
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer

    attr = _result_to_dict(result)
    styles = _pdf_styles()
    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=A4,
        leftMargin=20 * mm,
        rightMargin=20 * mm,
        topMargin=20 * mm,
        bottomMargin=20 * mm,
    )

    story = _pdf_intro_story(
        attr,
        _safe_text(symbol, max_len=80),
        _safe_text(run_id, max_len=80),
        _safe_text(strategy, max_len=80),
        styles,
    )
    story.extend(_pdf_metrics_story(attr.get("cumulative", {}), attr, styles))
    if enable_chart:
        story.extend(_pdf_chart_story(attr, styles))
    story.extend(_pdf_sector_story(attr, styles))
    story.append(Spacer(1, 8 * mm))
    story.append(Paragraph(
        "*Vibe Trading 量化回测系统 · "
        f"{datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}*",
        styles["footer"],
    ))
    doc.build(story)
    return buf.getvalue()
