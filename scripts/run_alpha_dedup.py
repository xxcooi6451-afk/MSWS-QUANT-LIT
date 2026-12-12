"""Full-library factor correlation dedup and clustering.

Evaluates every factor in the unified library on a synthetic panel, builds a
factor-by-time matrix, then runs correlation clustering and representative
selection. Writes docs/audit/ALPHA_DEDUP_REPORT.md.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, ".")

from quant.factors.alpha.baseline import (
    cross_sectional_preprocess,
    make_synthetic_panel,
)
from quant.factors.alpha.library import library
from quant.factors.mining.gp_v2.orthogonalization.clustering import (
    ClusteringConfig,
    ClusteringMethod,
    FactorClusterer,
    remove_redundant_factors,
)
from quant.services.advanced_mining import UnifiedEvaluator, VectorizedConfig

THRESHOLDS = (0.5, 0.7, 0.9)
REPORT_PATH = "docs/audit/ALPHA_DEDUP_REPORT.md"


def build_factor_matrix(panel, n_jobs: int = 1) -> tuple[pd.DataFrame, list[str], list[str]]:
    """Return (factor-by-time matrix, factor ids, errors)."""
    p, fwd = panel
    ev = UnifiedEvaluator(p, fwd, VectorizedConfig(n_jobs=n_jobs, use_cache=True, min_periods=5))

    series: dict[str, pd.Series] = {}
    errors: list[str] = []
    for factor in library.all():
        try:
            fdf = ev.evaluate_expression(factor.expression)
            fdf = cross_sectional_preprocess(fdf, "winsorize+standardize")
            series[factor.id] = fdf.mean(axis=1)
        except Exception as exc:
            errors.append(f"{factor.id}: {exc}")

    mat = pd.DataFrame(series).dropna(how="all")
    return mat, list(series.keys()), errors


def dedup_by_threshold(filled: pd.DataFrame, ids: list[str]) -> dict[float, tuple[int, float]]:
    """Return {threshold: (kept_count, dedup_percent)}."""
    out: dict[float, tuple[int, float]] = {}
    for thr in THRESHOLDS:
        _, kept_idx = remove_redundant_factors(filled.values, threshold=thr)
        out[thr] = (len(kept_idx), 100.0 * (1.0 - len(kept_idx) / len(ids)))
    return out


def kept_category_counts(kept_ids: list[str]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for fid in kept_ids:
        f = library.get(fid)
        if f is not None:
            counts[f.category.value] = counts.get(f.category.value, 0) + 1
    return counts


def write_report(ids, errors, n_clusters, thr_results, kept_ids, category_counts, elapsed):
    lines = [
        "# 全量因子库相关性去重报告",
        "",
        f"- 因子总数: {len(ids)}",
        f"- 评估错误: {len(errors)}",
        "- 面板: 200 交易日 x 30 标的 (合成)",
        "- 聚类方法: 层次聚类",
        f"- 聚类数 (threshold=0.7): {n_clusters}",
        "",
        "## 各阈值去重结果",
        "",
        "| 阈值 | 保留 | 去重率 |",
        "| --- | --- | --- |",
    ]
    for thr, (kept_n, pct) in sorted(thr_results.items()):
        lines.append(f"| {thr:.1f} | {kept_n} | {pct:.1f}% |")
    lines += [
        "",
        f"- 去重后保留 (0.7): {len(kept_ids)}",
        f"- 耗时: {elapsed:.1f}s",
        "",
        "## 保留因子分类分布",
        "",
        "| 分类 | 数量 |",
        "| --- | --- |",
    ]
    for cat, cnt in sorted(category_counts.items()):
        lines.append(f"| {cat} | {cnt} |")
    lines += ["", "## 保留因子清单", "", ", ".join(kept_ids), ""]
    if errors:
        lines += ["## 评估错误", ""] + [f"- {e}" for e in errors[:50]] + [""]
    with Path(REPORT_PATH).open("w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))


def main():
    t0 = time.time()
    print("building synthetic panel ...", flush=True)
    panel = make_synthetic_panel(200, 30)

    print(f"evaluating {len(library.all())} factors ...", flush=True)
    mat, ids, errors = build_factor_matrix(panel)
    print("factor matrix shape:", mat.shape, "errors:", len(errors), flush=True)

    filled = mat.ffill().bfill().fillna(0.0)
    thr_results = dedup_by_threshold(filled, ids)
    for thr, (kept_n, pct) in sorted(thr_results.items()):
        print(
            f"threshold {thr:.1f} -> kept {kept_n} / {len(ids)} "
            f"(dedup {pct:.1f}%)",
            flush=True,
        )

    cfg = ClusteringConfig(method=ClusteringMethod.HIERARCHICAL, threshold=0.7)
    n_clusters = FactorClusterer(cfg).fit(filled.values).get_result().n_clusters
    print("n_clusters (0.7):", n_clusters, flush=True)

    _, kept_idx = remove_redundant_factors(filled.values, threshold=0.7)
    kept_ids = [ids[i] for i in kept_idx]
    cat_counts = kept_category_counts(kept_ids)
    print("kept by category:", cat_counts, flush=True)

    elapsed = time.time() - t0
    write_report(ids, errors, n_clusters, thr_results, kept_ids, cat_counts, elapsed)
    print(f"elapsed: {elapsed:.1f}s", flush=True)
    print("REPORT WRITTEN", REPORT_PATH, flush=True)


if __name__ == "__main__":
    main()
