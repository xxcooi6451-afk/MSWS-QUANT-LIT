"""Tests for the unified factor library aggregation."""
from quant.factors.alpha.library import (
    ALL_FACTORS,
    get_library,
    library,
)


def test_total_factor_count():
    # 191 alpha + 24 microstructure + 16 alternative
    assert len(ALL_FACTORS) == 231


def test_all_valid():
    res = library.validate()
    assert res["invalid"] == 0
    assert res["valid"] == res["total"] == 231


def test_families():
    fams = library.families()
    assert fams["alpha"] == 191
    assert fams["microstructure"] == 24
    assert fams["alternative"] == 16


def test_lookup_by_id():
    f = library.get("Alpha001")
    assert f is not None
    assert f.id == "Alpha001"
    f2 = library.get("Micro001")
    assert f2 is not None


def test_category_report_sums():
    report = library.category_report()
    total = sum(v["total"] for v in report.values())
    assert total == 231


def test_singleton():
    assert get_library() is library


def test_expressions_count():
    assert len(library.expressions()) == 231
