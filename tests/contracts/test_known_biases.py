"""回测输出 KnownBiases 结构化段落契约测试（round10 阶段 3.3 / R4 P2-08）。

守护原则（round10 验收标准：所有回测输出含 KnownBiases 结构化段落）：
  1. 单标的 rec 含 known_biases 结构化字段（5 个固定子键，各含非空 note）
  2. 组合 rec 同样含 known_biases
  3. 双轨 rec 同样含 known_biases
  4. slippage_model 反映 config 的实际滑点费率
  5. build_known_biases 为纯函数模块，可独立调用（无引擎/网络依赖）
  6. report.py 可导入（语法完整）且 markdown 页脚含已知偏差清单
"""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "deploy"))

import quant.services.backtest_service as bs

# 与 quant/backtest/report.py 页脚对齐的 5 个固定子键（round10 阶段 3.3）
_KNOWN_BIASES_KEYS = {
    "clearing_risk", "t_plus_1", "slippage_model",
    "dividend_adjustment", "price_limit",
}

# ── 假 K 线（50 根 > 40，免网络）──────────────────────────────────────────

_MOCK_BARS = [
    {"date": f"2024-{(i // 28) + 1:02d}-{(i % 28) + 1:02d}",
     "open": 100.0 + i, "close": 100.5 + i,
     "high": 101.0 + i, "low": 99.5 + i, "volume": 1000000 + i * 1000}
    for i in range(50)
]


def _mock_config(**extra):
    cfg = {
        "code": "sh600519",
        "start": "2024-01-01",
        "end": "2024-03-01",
        "type": "ma_cross",
        "params": {"short": 5, "long": 20},
        "cash": 100000.0,
        "fee": 0.0003,
        # 显式 *_rate（IFC §5 无歧义；"slippage" 是百分数语义，0.001 → 1e-05）
        "slippage_rate": 0.001,
        "data_source": "tencent",
    }
    cfg.update(extra)
    return cfg


class _CoreStub:
    """最小 core 桩（信号全零：无成交路径同样覆盖 known_biases）。"""

    def __init__(self, counts):
        self._counts = counts

    @staticmethod
    def norm_code(c):
        return (c or "").strip().lower()

    def tencent_klines(self, code, start, end):
        self._counts["tencent"] += 1
        return list(_MOCK_BARS)

    @staticmethod
    def signals_ma(closes, short, long_):
        return [0] * len(closes)

    @staticmethod
    def signals_macd(closes, fast, slow, signal):
        return [0] * len(closes)

    @staticmethod
    def signals_rsi(closes, n, low, high):
        return [0] * len(closes)

    @staticmethod
    def signals_kdj(bars, n, m1, m2):
        return [0] * len(bars)

    @staticmethod
    def signals_boll(closes, n, k):
        return [0] * len(closes)


@pytest.fixture
def harness(tmp_path, monkeypatch):
    counts = {"tencent": 0, "feed": 0}
    core_stub = _CoreStub(counts)

    monkeypatch.setattr(bs, "_core", core_stub)
    monkeypatch.setattr("quant.backtest.strategy._core", core_stub)

    import quant.data.provider as provider

    def fake_tencent_klines(code, start, end):
        counts["tencent"] += 1
        return list(_MOCK_BARS)

    monkeypatch.setattr(provider._core, "tencent_klines", fake_tencent_klines)

    def fake_fetch_klines(code, start, end, **kw):
        counts["feed"] += 1
        return list(_MOCK_BARS)

    monkeypatch.setattr(provider, "fetch_klines", fake_fetch_klines)
    monkeypatch.setattr(bs, "log_event", lambda **kw: None)
    monkeypatch.setattr(bs, "DB_PATH", str(tmp_path / "test.db"))
    monkeypatch.setattr(bs, "RUNS_D", str(tmp_path / "runs"))
    monkeypatch.setattr(bs, "SETTINGS_P", tmp_path / "data" / "settings.json")

    class Harness:
        def run(self, cfg):
            return bs.BacktestService().run(cfg)

        counts_ = counts

    return Harness()


def _assert_known_biases(rec):
    kb = rec.get("known_biases")
    assert isinstance(kb, dict), "rec 应含 known_biases 结构化段落"
    assert set(kb.keys()) == _KNOWN_BIASES_KEYS
    for item in kb.values():
        assert isinstance(item, dict)
        assert isinstance(item.get("note"), str) and item["note"]


class TestKnownBiases:
    """回测输出的 KnownBiases 结构化段落（round10 阶段 3.3）。"""

    def test_single_rec_contains_known_biases(self, harness):
        """单标的 rec 含 5 个固定子键，各含非空 note。"""
        rec = harness.run(_mock_config())
        _assert_known_biases(rec)

    def test_slippage_model_reflects_config(self, harness):
        """slippage_model 反映 config 的实际滑点费率（0.001）。"""
        rec = harness.run(_mock_config())
        sm = rec["known_biases"]["slippage_model"]
        assert sm.get("rate") == pytest.approx(0.001)

    def test_portfolio_rec_contains_known_biases(self, harness):
        """组合 rec 同样含 known_biases 结构化段落。"""
        rec = harness.run(_mock_config(
            engine_version="portfolio",
            portfolio={"codes": ["sh600519", "sz000858"],
                       "mode": "equal_weight"},
            fee=0, slippage_rate=0))
        _assert_known_biases(rec)

    def test_dual_track_rec_contains_known_biases(self, harness, tmp_path):
        """双轨 rec 同样含 known_biases 结构化段落。"""
        rec = harness.run(_mock_config(_dual_track=True))
        _assert_known_biases(rec)
        assert (tmp_path / "runs" / f"{rec['id']}_dual.json").is_file()

    def test_build_known_biases_pure_function(self):
        """build_known_biases 纯函数可独立调用（无引擎/网络依赖）。"""
        from quant.backtest.known_biases import build_known_biases
        kb = build_known_biases(slippage_rate=0.002)
        assert set(kb.keys()) == _KNOWN_BIASES_KEYS
        assert kb["slippage_model"]["rate"] == pytest.approx(0.002)


class TestReportFooter:
    """markdown 报告页脚与结构化段落对齐（report.py 页脚已知偏差清单）。"""

    def test_report_imports_with_footer(self):
        """report.py 可导入（语法完整），页脚含已知偏差清单标题。"""
        import quant.backtest.report as rpt  # noqa: F401

        footer_src = Path(rpt.__file__).read_text(encoding="utf-8")
        assert "已知偏差与局限" in footer_src
        assert "T+1 限制" in footer_src
        assert "价格限制" in footer_src
