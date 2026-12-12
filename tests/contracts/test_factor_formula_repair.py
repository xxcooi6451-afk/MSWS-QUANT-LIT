"""Contract for the persisted-formula repair script."""
from __future__ import annotations

import json

from scripts.repair_factor_formulas import repair


def _write_manifest(path, formula: str, operator: str = "volatility_5",
                    window: int = 5):
    path.write_text(json.dumps({
        "version": 1,
        "factors": {
            "generated/volatility_5": {
                "zoo": "generated",
                "id": "volatility_5",
                "meta": {
                    "operator": operator,
                    "window": window,
                    "formula": formula,
                },
            }
        },
    }), encoding="utf-8")
    return path


def test_repair_fixes_corrupted_formula(tmp_path):
    path = _write_manifest(
        tmp_path / "manifest.json", "rolli5g_std(pct_cha5ge(close, 1), 5)"
    )

    result = repair(path, apply=True)

    assert len(result["fixed"]) == 1
    data = json.loads(path.read_text(encoding="utf-8"))
    meta = data["factors"]["generated/volatility_5"]["meta"]
    assert meta["formula"] == "rolling_std(pct_change(close, 1), 5)"
    assert (tmp_path / "manifest.json.bak").exists()


def test_repair_leaves_clean_formula_untouched(tmp_path):
    path = _write_manifest(
        tmp_path / "manifest.json", "rolling_std(pct_change(close, 1), 5)"
    )

    result = repair(path, apply=True)

    assert result["fixed"] == []
    assert not (tmp_path / "manifest.json.bak").exists()


def test_repair_reports_unknown_template(tmp_path):
    path = _write_manifest(
        tmp_path / "manifest.json", "fo5o(close)", operator="unknown_5"
    )

    result = repair(path, apply=False)

    assert result["fixed"] == []
    assert result["skipped"]
