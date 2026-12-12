"""Security regressions for generated factors and model persistence."""
from __future__ import annotations

import ast
import pickle
import subprocess
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest

from quant.factors.mining.lightgbm.ai_miner import AIFactorMiner
from quant.factors.mining.lightgbm.trainer import LightGBMFactorRanker

ROOT = Path(__file__).resolve().parents[4]


def _market_frame() -> pd.DataFrame:
    dates = pd.date_range("2026-01-01", periods=25, freq="B")
    frames = []
    for offset, code in enumerate(("A", "B")):
        close = np.arange(1, 26, dtype=float) + offset
        frames.append(pd.DataFrame({
            "ts_code": code,
            "trade_date": dates,
            "close": close,
            "ret_1d": pd.Series(close).pct_change().shift(-1),
        }))
    return pd.concat(frames, ignore_index=True)


def test_builtin_factor_template_remains_executable():
    miner = AIFactorMiner()
    factor = miner.describe_to_code("20 day momentum")

    result = miner.validate_factor(factor, _market_frame())

    assert factor["template_id"] == "momentum_20_lagged"
    assert result["factor_name"] == "calc_factor"
    assert result["valid_samples"] == 8


def test_untrusted_factor_code_is_rejected_without_execution(tmp_path):
    marker = tmp_path / "executed"
    code = (
        "def calc_factor(df):\n"
        "    from pathlib import Path\n"
        f"    Path({str(marker)!r}).write_text('executed')\n"
        "    return df['close']\n"
    )
    factor = {"name": "calc_factor", "code": code, "description": "untrusted"}

    with pytest.raises(ValueError, match="内置模板"):
        AIFactorMiner().validate_factor(factor, _market_frame())

    assert not marker.exists()


def test_factor_description_is_encoded_as_a_string_literal():
    description = '"""\nINJECTED = True\n"""'

    factor = AIFactorMiner().describe_to_code(description)

    tree = ast.parse(factor["code"])
    function = next(node for node in tree.body if isinstance(node, ast.FunctionDef))
    assert ast.get_docstring(function, clean=False) == description


def test_trainer_import_does_not_add_a_broad_warning_ignore():
    script = (
        "import warnings\n"
        "import quant.factors.mining.lightgbm.trainer\n"
        "assert not any(\n"
        "    action == 'ignore' and message is None and category is Warning\n"
        "    for action, message, category, _, _ in warnings.filters\n"
        ")\n"
    )

    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )

    assert result.returncode == 0, result.stdout + result.stderr


def test_model_round_trip_uses_native_booster_and_json(tmp_path, monkeypatch):
    import quant.factors.mining.lightgbm.trainer as trainer_module

    monkeypatch.setattr(trainer_module, "MODEL_DIR", tmp_path)
    features = pd.DataFrame({
        "feature_a": np.arange(12, dtype=float),
        "feature_b": np.linspace(1, 2, 12),
    })
    labels = pd.Series([0, 1] * 6)
    ranker = LightGBMFactorRanker()
    ranker.model = lgb.train(
        {"objective": "binary", "verbosity": -1, "min_data_in_leaf": 1},
        lgb.Dataset(features, label=labels),
        num_boost_round=3,
    )
    ranker.feature_names = list(features.columns)

    ranker.save("round_trip")

    assert (tmp_path / "round_trip.txt").is_file()
    assert (tmp_path / "round_trip.json").is_file()
    assert not (tmp_path / "round_trip.pkl").exists()
    restored = LightGBMFactorRanker().load("round_trip")
    assert restored.feature_names == list(features.columns)
    np.testing.assert_allclose(
        restored.model.predict(features), ranker.model.predict(features),
    )


@pytest.mark.parametrize(
    "name", ["", "../escape", "nested/model", "C:\\temp\\model", "a.b", "a b"],
)
def test_model_name_cannot_escape_the_model_directory(tmp_path, monkeypatch, name):
    import quant.factors.mining.lightgbm.trainer as trainer_module

    monkeypatch.setattr(trainer_module, "MODEL_DIR", tmp_path)
    ranker = LightGBMFactorRanker()

    with pytest.raises(ValueError, match="模型名称"):
        ranker.save(name)

    assert list(tmp_path.iterdir()) == []


def test_legacy_pickle_model_is_not_deserialized(tmp_path, monkeypatch):
    import quant.factors.mining.lightgbm.trainer as trainer_module

    monkeypatch.setattr(trainer_module, "MODEL_DIR", tmp_path)
    with (tmp_path / "legacy.pkl").open("wb") as handle:
        pickle.dump({"model": object(), "feature_names": []}, handle)

    with pytest.raises(ValueError, match="旧 pickle"):
        LightGBMFactorRanker().load("legacy")


def test_model_metadata_must_be_an_object(tmp_path, monkeypatch):
    import quant.factors.mining.lightgbm.trainer as trainer_module

    monkeypatch.setattr(trainer_module, "MODEL_DIR", tmp_path)
    (tmp_path / "invalid.txt").write_text("model", encoding="utf-8")
    (tmp_path / "invalid.json").write_text("[]", encoding="utf-8")

    with pytest.raises(TypeError, match="模型元数据必须是 JSON 对象"):
        LightGBMFactorRanker().load("invalid")
