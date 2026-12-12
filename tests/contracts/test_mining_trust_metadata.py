"""P1-4：挖掘落库结果必须带 purged-CV / multiple-testing（或缺省 UNKNOWN）。"""

from __future__ import annotations

import json

from quant.factors.mining.factor_library.auto_mining import (
    MiningTask,
    ensure_trust_metadata,
)


def test_ensure_trust_metadata_fills_unknown():
    meta = ensure_trust_metadata({})
    assert meta["purged_cv"]["status"] == "UNKNOWN"
    assert meta["multiple_testing"]["status"] == "UNKNOWN"


def test_ensure_trust_metadata_maps_correction():
    meta = ensure_trust_metadata(
        {
            "correction": {
                "method": "bh_fdr",
                "alpha": 0.05,
                "n_tests": 10,
                "n_survived": 3,
            },
            "purged_cv": {"mean_score": 0.12},
        }
    )
    assert meta["purged_cv"]["status"] == "ok"
    assert meta["multiple_testing"]["status"] == "ok"
    assert meta["multiple_testing"]["method"] == "bh_fdr"
    assert meta["multiple_testing"]["n_survived"] == 3


def test_ensure_trust_metadata_none_method_is_unknown():
    meta = ensure_trust_metadata({"correction": {"method": "none", "n_tests": 0}})
    assert meta["multiple_testing"]["status"] == "UNKNOWN"


def test_mining_task_to_dict_always_has_trust_fields(tmp_path):
    task = MiningTask()
    payload = task.to_dict()
    assert "purged_cv" in payload["metadata"]
    assert "multiple_testing" in payload["metadata"]
    assert payload["metadata"]["purged_cv"]["status"] == "UNKNOWN"
    assert payload["metadata"]["multiple_testing"]["status"] == "UNKNOWN"

    task.metadata = {
        "correction": {"method": "holm", "n_tests": 4, "n_survived": 2},
        "purged_cv": {"status": "ok", "n_factors": 2, "mean_score": 0.05},
    }
    out = tmp_path / "task.json"
    out.write_text(json.dumps(task.to_dict(), ensure_ascii=False), encoding="utf-8")
    loaded = json.loads(out.read_text(encoding="utf-8"))
    assert loaded["metadata"]["purged_cv"]["status"] == "ok"
    assert loaded["metadata"]["multiple_testing"]["method"] == "holm"


def test_factor_record_raw_params_require_trust_keys():
    """装配落库因子时 raw_params 应携带信任字段（由 pipeline 写入）。"""
    from quant.factors.mining.factor_library.models import FactorParams

    params = FactorParams(
        template_name="gp_v2",
        raw_params={
            "purged_cv": {"status": "UNKNOWN"},
            "multiple_testing": {"status": "UNKNOWN"},
        },
    )
    raw = params.to_dict()["raw_params"]
    assert "purged_cv" in raw and "status" in raw["purged_cv"]
    assert "multiple_testing" in raw and "status" in raw["multiple_testing"]
