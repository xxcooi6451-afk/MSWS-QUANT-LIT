"""Cluster summaries persist to the factor store and annotate the manifest."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import pandas as pd
import pytest

from quant.data.factor_store import store_factor
from quant.services.advanced_mining.llm_proposer import (
    ClusterSummary,
    annotate_factor_clusters,
    load_cluster_report,
    write_cluster_report,
)


@pytest.fixture()
def factor_root():
    root = Path(__file__).resolve().parent / "_cluster_report_tmp"
    if root.exists():
        shutil.rmtree(root)
    root.mkdir(parents=True)
    yield root
    shutil.rmtree(root, ignore_errors=True)


def _clusters() -> list[ClusterSummary]:
    return [
        ClusterSummary(
            cluster_id=0,
            size=2,
            representative="ts_mean(close, 5)",
            members=("ts_mean(close, 5)", "ts_mean(close, 5) * 2"),
            name="趋势动量",
            explanation="由均线类算子主导。",
            source="heuristic",
        ),
        ClusterSummary(
            cluster_id=1,
            size=1,
            representative="ts_rank(volume, 10)",
            members=("ts_rank(volume, 10)",),
            name="量能强弱",
            explanation="由成交量分位主导。",
            source="llm",
        ),
    ]


def test_write_and_load_cluster_report(factor_root):
    path = write_cluster_report(_clusters(), root=factor_root)
    assert path.name == "clusters.json"
    assert path.exists()

    report = load_cluster_report(root=factor_root)
    assert report["source"] == "mixed"  # heuristic + llm in one report
    assert len(report["clusters"]) == 2
    assert report["clusters"][0]["name"] == "趋势动量"
    assert report["clusters"][1]["members"] == ["ts_rank(volume, 10)"]
    assert report["generated_at"]


def test_load_cluster_report_missing_file_degrades_gracefully(factor_root):
    report = load_cluster_report(root=factor_root)
    assert report == {"generated_at": None, "source": None, "clusters": []}

    (factor_root / "clusters.json").write_text("{not json", encoding="utf-8")
    assert load_cluster_report(root=factor_root)["clusters"] == []


def test_annotate_factor_clusters_updates_matching_manifest_entries(factor_root):
    frame = pd.DataFrame({"S0": [1.0, 2.0], "S1": [3.0, 4.0]})
    store_factor(
        "generated",
        "trend_a",
        frame,
        meta={"expression": "ts_mean(close, 5)", "formula": "ts_mean(close, 5)"},
        root=factor_root,
    )
    store_factor(
        "generated",
        "other_b",
        frame,
        meta={"expression": "ts_std(close, 20)"},
        root=factor_root,
    )

    updated = annotate_factor_clusters(_clusters(), root=factor_root)
    assert list(updated) == ["generated/trend_a"]
    assert updated["generated/trend_a"]["name"] == "趋势动量"

    manifest = json.loads((factor_root / "manifest.json").read_text(encoding="utf-8"))
    matched = manifest["factors"]["generated/trend_a"]["meta"]["cluster"]
    assert matched["cluster_id"] == 0
    assert matched["source"] == "heuristic"
    assert "cluster" not in (manifest["factors"]["generated/other_b"]["meta"] or {})


def test_annotate_without_factors_is_noop(factor_root):
    assert annotate_factor_clusters(_clusters(), root=factor_root) == {}
