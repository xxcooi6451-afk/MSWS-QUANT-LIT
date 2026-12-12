"""IFC-R3 §5 单位契约：前端百分数 → BacktestService *_rate 映射。

迁移期最危险边界：前端沿用百分数/旧键名，M0 Service 层映射为 *_rate。
映射错一位就是 100 倍静默 bug，故单独设卡（本文件直接行为断言）。
"""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from quant.policies import CostPolicy  # noqa: E402
from quant.services.backtest_service import map_frontend_params  # noqa: E402


def test_mapping_layer_exists_and_divides_by_100():
    out = map_frontend_params({"fee": 3, "slippage": 0.1, "code": "600519"})
    assert out["fee_rate"] == pytest.approx(0.03)
    assert out["slippage_rate"] == pytest.approx(0.001)
    assert "fee" not in out and "slippage" not in out


def test_mapping_defaults_match_legacy():
    out = map_frontend_params({})
    assert out["fee_rate"] == pytest.approx(0.0003)
    assert out["slippage_rate"] == pytest.approx(0.001)


def test_mapping_accepts_frontend_defaults():
    out = map_frontend_params({"fee": 0.03, "slippage": 0.1})
    assert out["fee_rate"] == pytest.approx(0.0003)
    assert out["slippage_rate"] == pytest.approx(0.001)


def test_mapping_rejects_ambiguous_units():
    with pytest.raises(ValueError, match="歧义"):
        map_frontend_params({"fee": 3, "fee_rate": 0.03})
    with pytest.raises(ValueError, match="歧义"):
        map_frontend_params({"slippage": 0.1, "slippage_rate": 0.001})


def test_rate_keys_passthrough_untouched():
    out = map_frontend_params({"fee_rate": 0.0005, "slippage_rate": 0.002})
    assert out["fee_rate"] == 0.0005
    assert out["slippage_rate"] == 0.002


def test_engine_entry_rejects_unsuffixed_keys():
    with pytest.raises(TypeError):
        CostPolicy(fee=0.0003)
    with pytest.raises(TypeError):
        CostPolicy(slippage=0.001)


def test_frontend_sends_raw_percent():
    src = (ROOT / "deploy" / "frontend" / "js" / "backtest.js").read_text(
        encoding="utf-8")
    # 前端必须直接读输入框并作为百分数封装进请求，禁止任何折算
    assert "parseFloat" in src, "前端应读取费率输入框原始百分数"
    assert "bt-fee" in src and "bt-slip" in src, \
        "前端应包含 fee/slippage 输入源"
    assert "/100" not in src and "*0.01" not in src, \
        "百分→率换算必须全部在 map_frontend_params，前端禁止再换算"
