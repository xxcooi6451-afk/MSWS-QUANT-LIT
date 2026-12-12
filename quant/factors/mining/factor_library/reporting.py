"""Factor Library Reporting & Presentation Layer

Turns the factor library into structures that a UI / notebook can render
directly:

  - factor tables (expression + code + LaTeX + metrics + status)
  - status / category distributions (for charts)
  - top-factor rankings
  - IC decay curves
  - a full Markdown report
  - a self-contained HTML report
"""

from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .models import FactorCategory, FactorStatus
from .storage import FactorStorage

# Default column layout for the factor list shown in the UI
LIST_COLUMNS = [
    "factor_id",
    "name",
    "status",
    "category",
    "icir",
    "stability",
    "decay_auc",
    "turnover",
    "composite_score",
    "grade",
    "expression",
    "latex",
    "validation_count",
    "created_at",
]


class FactorReporter:
    """Build presentation-ready views over a factor library."""

    def __init__(self, storage: FactorStorage):
        self.storage = storage

    # ------------------------------------------------------------ factor list
    def factor_table(
        self,
        status: FactorStatus | None = None,
        category: FactorCategory | None = None,
        min_icir: float = -1e9,
        search: str | None = None,
        limit: int = 500,
        order_by: str = "composite_score",
        order_desc: bool = True,
        include_code: bool = True,
    ) -> pd.DataFrame:
        """Return a flat table of factors for列表展示."""
        factors = self.storage.list_factors(
            status=status,
            category=category,
            min_icir=min_icir,
            limit=limit,
            order_by=order_by,
            order_desc=order_desc,
        )

        rows: list[dict[str, Any]] = []
        for f in factors:
            if search and search.lower() not in f.formula.expression.lower():
                continue
            row = {
                "factor_id": f.factor_id,
                "name": f.name,
                "status": f.status.value,
                "category": f.category.value,
                "icir": round(f.metrics.icir, 4),
                "stability": round(f.metrics.stability, 4),
                "decay_auc": round(f.metrics.decay_auc, 4),
                "turnover": round(f.metrics.turnover, 4),
                "composite_score": round(f.metrics.composite_score, 4),
                "grade": f.metrics.grade,
                "expression": f.formula.expression,
                "latex": f.formula.latex,
                "validation_count": f.validation_count,
                "last_validated": (
                    f.last_validated.isoformat() if f.last_validated else None
                ),
                "created_at": f.created_at.isoformat(),
                "source": f.lineage.source,
                "tags": ",".join(f.tags),
            }
            if include_code:
                row["code"] = f.formula.code
            rows.append(row)

        df = pd.DataFrame(rows)
        if not df.empty:
            front = [c for c in LIST_COLUMNS if c in df.columns]
            rest = [c for c in df.columns if c not in front]
            df = df[front + rest]
        return df

    def factor_detail(self, factor_id: str) -> dict[str, Any] | None:
        """Full detail payload for a single factor (drawer / modal view)."""
        f = self.storage.get(factor_id)
        if f is None:
            return None
        return {
            "factor_id": f.factor_id,
            "name": f.name,
            "status": f.status.value,
            "category": f.category.value,
            "expression": f.formula.expression,
            "latex": f.formula.latex,
            "code": f.formula.code,
            "params": f.params.to_dict(),
            "lineage": f.lineage.to_dict(),
            "metrics": f.metrics.to_dict(),
            "validation_count": f.validation_count,
            "validation_history": f.validation_history[-5:],
            "created_at": f.created_at.isoformat(),
            "last_validated": (
                f.last_validated.isoformat() if f.last_validated else None
            ),
            "tags": f.tags,
            "notes": f.notes,
        }

    # ------------------------------------------------------------ valid list
    def validity_lists(self, limit: int = 50) -> dict[str, pd.DataFrame]:
        """Grouped lists by validity state (strong / valid / decayed / failed)."""
        return {
            "strong": self.factor_table(
                status=FactorStatus.STRONG, limit=limit, include_code=False
            ),
            "valid": self.factor_table(
                status=FactorStatus.VALID, limit=limit, include_code=False
            ),
            "weak": self.factor_table(
                status=FactorStatus.WEAK, limit=limit, include_code=False
            ),
            "decayed": self.factor_table(
                status=FactorStatus.DECAYED, limit=limit, include_code=False
            ),
            "failed": self.factor_table(
                status=FactorStatus.FAILED, limit=limit, include_code=False
            ),
        }

    # ------------------------------------------------------------ charts data
    def status_distribution(self) -> dict[str, int]:
        """Counts per status (for pie / bar charts)."""
        stats = self.storage.get_statistics()
        return stats.get("by_status", {})

    def category_distribution(self) -> dict[str, int]:
        """Counts per category."""
        stats = self.storage.get_statistics()
        return stats.get("by_category", {})

    def top_factors(
        self, n: int = 20, order_by: str = "composite_score"
    ) -> pd.DataFrame:
        """Top-N ranking payload for bar charts."""
        return self.factor_table(
            limit=n, order_by=order_by, order_desc=True, include_code=False
        )

    def quality_histogram(self, bins: int = 10) -> dict[str, Any]:
        """Histogram of composite scores for distribution charts."""
        factors = self.storage.list_factors(limit=10000)
        scores = np.array([f.metrics.composite_score for f in factors], dtype=float)
        if scores.size == 0:
            return {"bins": [], "counts": []}
        counts, edges = np.histogram(scores, bins=bins, range=(0.0, 1.0))
        return {
            "bins": [round(float(e), 3) for e in edges],
            "counts": [int(c) for c in counts],
        }

    # ------------------------------------------------------------- decay
    def decay_curve(
        self,
        factor_id: str,
        factor_data: dict[str, Any],
        forward_returns: pd.Series,
        max_lag: int = 20,
        min_assets: int = 10,
    ) -> dict[str, Any]:
        """Compute the IC-by-lag decay curve for one stored factor."""
        from .lisp_eval import evaluate_lisp_expression

        rec = self.storage.get(factor_id)
        if rec is None:
            return {"lags": [], "ic": []}

        idx = None
        for v in factor_data.values():
            idx = pd.Series(v).index
            break
        vals = evaluate_lisp_expression(
            rec.formula.expression,
            {k: np.asarray(v, dtype=float) for k, v in factor_data.items()},
        )
        fs = pd.Series(np.asarray(vals, dtype=float), index=idx)
        ret = forward_returns.reindex(idx)

        lags: list[int] = []
        ics: list[float] = []
        for lag in range(max_lag + 1):
            shifted = fs.shift(lag)
            pair = pd.DataFrame({"f": shifted, "r": ret}).dropna()
            if len(pair) < min_assets:
                continue
            c = pair["f"].corr(pair["r"], method="spearman")
            lags.append(lag)
            ics.append(round(float(c), 5) if pd.notna(c) else 0.0)
        return {"factor_id": factor_id, "lags": lags, "ic": ics}

    # ------------------------------------------------------------- reports
    def to_markdown(self, title: str = "Factor Library Report", top_n: int = 20) -> str:
        """Produce a Markdown report summarizing the library."""
        stats = self.storage.get_statistics()
        lines: list[str] = []
        lines.append("# " + title)
        lines.append("")
        lines.append("生成时间：" + datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
        lines.append("")
        lines.append("## 概览")
        lines.append("")
        lines.append(f"- 因子总数：{stats.get('total', 0)}")
        lines.append("- 状态分布：{}".format(stats.get("by_status", {})))
        lines.append("- 分类分布：{}".format(stats.get("by_category", {})))
        lines.append("- 来源分布：{}".format(stats.get("by_source", {})))
        avg = stats.get("avg_metrics", {})
        lines.append("- 平均 ICIR：{:.4f}".format(avg.get("icir", 0.0)))
        lines.append("- 平均稳定性：{:.4f}".format(avg.get("stability", 0.0)))
        lines.append("- 平均综合分：{:.4f}".format(avg.get("composite_score", 0.0)))
        lines.append("")

        lines.append(f"## 强相关因子（Top {top_n}）")
        lines.append("")
        strong = self.factor_table(
            status=FactorStatus.STRONG, limit=top_n, include_code=False
        )
        lines.append(self._df_to_md(strong) if not strong.empty else "_暂无强相关因子_")
        lines.append("")

        lines.append(f"## 失效因子（Top {top_n}）")
        lines.append("")
        failed = self.factor_table(
            status=FactorStatus.FAILED,
            limit=top_n,
            order_by="icir",
            order_desc=False,
            include_code=False,
        )
        lines.append(self._df_to_md(failed) if not failed.empty else "_暂无失效因子_")
        lines.append("")

        lines.append(f"## 衰减因子（Top {top_n}）")
        lines.append("")
        decayed = self.factor_table(
            status=FactorStatus.DECAYED, limit=top_n, include_code=False
        )
        lines.append(self._df_to_md(decayed) if not decayed.empty else "_暂无衰减因子_")
        lines.append("")

        lines.append("## 因子明细")
        lines.append("")
        top = self.storage.list_factors(
            limit=min(top_n, 10), order_by="composite_score"
        )
        for f in top:
            lines.append("### %s" % (f.name or f.factor_id))
            lines.append("")
            lines.append(
                f"- 状态：`{f.status.value}`　分类：`{f.category.value}`　"
                f"评级：`{f.metrics.grade}`"
            )
            lines.append(
                f"- ICIR：{f.metrics.icir:.4f}　稳定性：{f.metrics.stability:.4f}　"
                f"衰减：{f.metrics.decay_auc:.4f}　"
                f"换手率：{f.metrics.turnover:.4f}"
            )
            lines.append("- 公式：")
            lines.append("")
            lines.append("```latex")
            lines.append(f.formula.latex or f.formula.expression)
            lines.append("```")
            lines.append("")
            if f.formula.code:
                lines.append("- 代码：")
                lines.append("")
                lines.append("```python")
                lines.append(f.formula.code)
                lines.append("```")
                lines.append("")
        return "\n".join(lines)

    @staticmethod
    def _df_to_md(df: pd.DataFrame) -> str:
        if df.empty:
            return "_无数据_"
        cols = [
            c
            for c in [
                "name",
                "status",
                "icir",
                "stability",
                "decay_auc",
                "composite_score",
                "grade",
                "expression",
            ]
            if c in df.columns
        ]
        sub = df[cols].copy()
        header = "| " + " | ".join(cols) + " |"
        sep = "| " + " | ".join(["---"] * len(cols)) + " |"
        rows = []
        for _, r in sub.iterrows():
            cells = []
            for c in cols:
                val = str(r[c])
                if c == "expression":
                    val = "`" + val.replace("|", "\\|") + "`"
                cells.append(val)
            rows.append("| " + " | ".join(cells) + " |")
        return "\n".join([header, sep] + rows)

    def to_html(self, title: str = "Factor Library Report", top_n: int = 50) -> str:
        """Produce a self-contained HTML report (formula + code visible)."""
        self.to_markdown(title=title, top_n=top_n)
        stats = self.storage.get_statistics()
        table = self.factor_table(limit=top_n)
        html_table = (
            table.to_html(index=False, escape=True, classes="factor-table")
            if not table.empty
            else "<p>暂无因子</p>"
        )

        # Inline a small, dependency-free LaTeX-ish presentation
        return (
            '<!doctype html><html lang="zh"><head><meta charset="utf-8">'
            "<title>" + title + "</title>"
            "<style>"
            "body{font-family:-apple-system,Segoe UI,Roboto,sans-serif;"
            "margin:24px;color:#1f2933;}"
            "h1{font-size:22px;} h2{font-size:18px;margin-top:28px;}"
            ".cards{display:flex;gap:12px;flex-wrap:wrap;margin:16px 0;}"
            ".card{border:1px solid #d8dee4;border-radius:6px;padding:10px 14px;"
            "min-width:120px;}"
            ".card .k{font-size:12px;color:#5c6b7a;} .card .v{font-size:20px;"
            "font-weight:600;}"
            "table{border-collapse:collapse;width:100%;font-size:13px;}"
            "th,td{border:1px solid #d8dee4;padding:6px 8px;text-align:left;"
            "vertical-align:top;}"
            "th{background:#f5f7fa;}"
            "code,pre{font-family:ui-monospace,Consolas,monospace;font-size:12px;}"
            "pre{background:#f5f7fa;padding:8px;border-radius:6px;overflow:auto;}"
            "</style></head><body>"
            "<h1>" + title + "</h1>"
            '<div class="cards">'
            '<div class="card"><div class="k">因子总数</div>'
            '<div class="v">' + str(stats.get("total", 0)) + "</div></div>"
            '<div class="card"><div class="k">强相关</div><div class="v">'
            + str(stats.get("by_status", {}).get("strong", 0))
            + "</div></div>"
            '<div class="card"><div class="k">有效</div><div class="v">'
            + str(stats.get("by_status", {}).get("valid", 0))
            + "</div></div>"
            '<div class="card"><div class="k">失效</div><div class="v">'
            + str(stats.get("by_status", {}).get("failed", 0))
            + "</div></div>"
            '<div class="card"><div class="k">衰减</div><div class="v">'
            + str(stats.get("by_status", {}).get("decayed", 0))
            + "</div></div>"
            "</div>"
            "<h2>因子列表</h2>" + html_table + "</body></html>"
        )

    def save_markdown(self, path: str, **kwargs) -> str:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(self.to_markdown(**kwargs), encoding="utf-8")
        return str(p)

    def save_html(self, path: str, **kwargs) -> str:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(self.to_html(**kwargs), encoding="utf-8")
        return str(p)


__all__ = ["FactorReporter", "LIST_COLUMNS"]
