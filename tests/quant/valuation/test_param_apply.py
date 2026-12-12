"""阶段 E：已审批参数对照 diff 落盘 YAML。"""
from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from quant.valuation import param_audit as pa
from quant.valuation import param_apply as apply
from quant.valuation import params


def _write_base_yaml(path: Path) -> None:
    path.write_text(
        yaml.safe_dump(
            {
                "system": {"parameter_version": "t0", "model_version": "1.0.0"},
                "valuation": {
                    "pe": {
                        "stable_base": 18.0,
                        "calibration_status": "uncalibrated",
                    }
                },
            },
            allow_unicode=True,
            sort_keys=False,
        ),
        encoding="utf-8",
    )


def test_apply_flat_diff_sets_nested():
    base = {"valuation": {"pe": {"stable_base": 18.0}}}
    out = apply.apply_flat_diff(
        base,
        [{"path": "valuation.pe.stable_base", "before": 18.0, "after": 20.0}],
    )
    assert out["valuation"]["pe"]["stable_base"] == 20.0
    assert base["valuation"]["pe"]["stable_base"] == 18.0


def test_preview_and_apply_requires_confirm(tmp_path, monkeypatch):
    yaml_path = tmp_path / "model_parameters.yaml"
    _write_base_yaml(yaml_path)
    monkeypatch.setenv("VIBE_VALUATION_PARAMS", str(yaml_path))
    monkeypatch.setenv("VIBE_VALUATION_PARAM_CHANGES_DIR", str(tmp_path / "pch"))
    monkeypatch.setenv("VIBE_VALUATION_PARAMS_BACKUP_DIR", str(tmp_path / "bak"))
    params.clear_params_cache()

    rec = pa.propose_parameter_change(
        parameter_version="2026.12.applied",
        before={"valuation": {"pe": {"stable_base": 18.0}}},
        after={
            "valuation": {
                "pe": {
                    "stable_base": 19.5,
                    "calibration_status": "sample_calibrated",
                }
            }
        },
        author="a",
        effective_date="2020-01-01",
    )
    preview = apply.preview_apply_change(rec["change_id"])
    assert preview["can_apply"] is False
    assert preview["proposed_params"]["valuation"]["pe"]["stable_base"] == 19.5

    with pytest.raises(PermissionError):
        apply.apply_change_to_yaml(
            rec["change_id"],
            confirm_token=f"APPLY:{rec['change_id']}",
            role="admin",
        )

    pa.approve_parameter_change(rec["change_id"], approver="r", role="admin")
    preview2 = apply.preview_apply_change(rec["change_id"])
    assert preview2["can_apply"] is True

    with pytest.raises(PermissionError, match="confirm_token"):
        apply.apply_change_to_yaml(
            rec["change_id"], confirm_token="yes", role="admin"
        )

    out = apply.apply_change_to_yaml(
        rec["change_id"],
        confirm_token=f"APPLY:{rec['change_id']}",
        actor="ops",
        role="admin",
    )
    assert out["ok"] is True
    assert Path(out["backup_path"]).is_file()
    loaded = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    assert loaded["valuation"]["pe"]["stable_base"] == 19.5
    assert loaded["system"]["parameter_version"] == "2026.12.applied"
    changed = pa.load_change(rec["change_id"])
    assert changed["status"] == "PROMOTED"
    assert changed.get("yaml_applied") is True
    params.clear_params_cache()
