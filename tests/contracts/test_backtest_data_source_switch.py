"""回测链路数据源开关契约测试（P1 Task3 / P1-2）。

守护原则：
  1. 默认（config/settings 均无 data_source）→ tencent 单源（标的+基准各 1 次）
  2. config.data_source == "feed" → quant.data.provider.fetch_klines（标的+基准各 1 次）
  3. settings.data_source 兜底（config 未指定时生效）
  4. config 显式值优先于 settings
  5. 血缘：run 记录含 data_source 字段，且发出 data_source_used 日志事件
  6. P1-2：tencent 分支收口到 Provider 体系——取数经 TencentProvider.fetch，
     不再直连 core.tencent_klines；"tencent 失败即失败"的单源语义不变
"""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "deploy"))

import quant.data.provider as provider
import quant.services.backtest_service as bs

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
        "slippage": 0.001,
    }
    cfg.update(extra)
    return cfg


class _CoreStub:
    """统计 tencent_klines 调用次数的最小 core 桩。"""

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
    logs = []

    core_stub = _CoreStub(counts)
    monkeypatch.setattr(bs, "_core", core_stub)
    monkeypatch.setattr("quant.backtest.strategy._core", core_stub)

    # P1-2：tencent 分支收口后经 provider._core 取数（与 bs._core 同为
    # sys.modules["core"] 模块对象，但替换 bs._core 引用不影响它）——
    # 必须直接 patch core 模块属性才能拦截；strategy 纯函数仍走 core_stub。
    def fake_tencent_klines(code, start, end):
        counts["tencent"] += 1
        return list(_MOCK_BARS)

    monkeypatch.setattr(provider._core, "tencent_klines", fake_tencent_klines)

    def fake_fetch_klines(code, start, end, **kw):
        counts["feed"] += 1
        return list(_MOCK_BARS)

    monkeypatch.setattr(provider, "fetch_klines", fake_fetch_klines)

    # 拦日志事件，验证血缘
    monkeypatch.setattr(bs, "log_event",
                        lambda **kw: logs.append(kw))

    monkeypatch.setattr(bs, "DB_PATH", str(tmp_path / "test.db"))
    monkeypatch.setattr(bs, "RUNS_D", str(tmp_path / "runs"))
    # settings 文件指向空目录 → 默认无 data_source
    settings_p = tmp_path / "data" / "settings.json"
    monkeypatch.setattr(bs, "SETTINGS_P", settings_p)

    class Harness:
        def run(self, cfg):
            return bs.BacktestService().run(cfg)

        def write_settings(self, obj):
            settings_p.parent.mkdir(parents=True, exist_ok=True)
            settings_p.write_text(json.dumps(obj), encoding="utf-8")

        counts_ = counts
        logs_ = logs

    return Harness()


class TestDataSourceSwitch:
    """数据源决策 + 血缘。"""

    def test_default_uses_stockdb(self, harness, monkeypatch):
        """config/settings 均未指定 → stockdb 本地库（默认）。"""
        calls = []

        class _FakeStockDB:
            def is_available(self):
                return True

            def fetch(self, code, start, end, *, period="1d"):
                calls.append((code, period))
                return SimpleNamespace(bars=list(_MOCK_BARS), request=None)

        monkeypatch.setattr(
            "quant.data.providers.stockdb_local.StockDBLocalProvider",
            _FakeStockDB,
        )
        rec = harness.run(_mock_config())
        assert len(calls) == 2, "标的+基准应各经 StockDBLocalProvider.fetch 一次"
        assert harness.counts_["tencent"] == 0
        assert harness.counts_["feed"] == 0
        assert rec["data_source"] == "stockdb"
        assert any(
            e.get("event") == "data_source_used" and e.get("source") == "stockdb"
            for e in harness.logs_
        )

    def test_tencent_branch_goes_through_provider(self, harness, monkeypatch):
        """P1-2：tencent 分支收口到 Provider 体系——取数经 TencentProvider.fetch。

        标的+基准各经 fetch 一次（period="1d"），且不再直连 core.tencent_klines。
        """
        calls = []

        class _FakeTencentProvider:
            def fetch(self, code, start, end, *, period="1d"):
                calls.append((code, period))
                return SimpleNamespace(bars=list(_MOCK_BARS), request=None)

        monkeypatch.setattr(provider, "TencentProvider", _FakeTencentProvider)
        rec = harness.run(_mock_config(data_source="tencent"))
        assert len(calls) == 2, "标的+基准应各经 TencentProvider.fetch 取数一次"
        assert all(p == "1d" for _, p in calls), "回测日线应显式 period='1d'"
        assert harness.counts_["tencent"] == 0, \
            "收口后不得再直连 core.tencent_klines 绕过 Provider"
        assert rec["data_source"] == "tencent"

    def test_feed_branch_never_instantiates_tencent_provider(
            self, harness, monkeypatch):
        """P1-2：feed 分支不得实例化 TencentProvider（多源回退与单源语义互不混入）。"""

        class _Bomb:
            def __init__(self):
                raise AssertionError("feed 分支不应实例化 TencentProvider")

        monkeypatch.setattr(provider, "TencentProvider", _Bomb)
        rec = harness.run(_mock_config(data_source="feed"))
        assert harness.counts_["feed"] == 2
        assert harness.counts_["tencent"] == 0
        assert rec["data_source"] == "feed"

    def test_config_feed_routes_to_datafeed(self, harness):
        """config.data_source="feed" → fetch_klines 2 次（标的+基准），tencent 0 次。"""
        rec = harness.run(_mock_config(data_source="feed"))
        assert harness.counts_["feed"] == 2
        assert harness.counts_["tencent"] == 0
        assert rec["data_source"] == "feed"
        assert any(e.get("event") == "data_source_used"
                   and e.get("source") == "feed"
                   for e in harness.logs_)

    def test_settings_feed_when_config_absent(self, harness):
        """settings.data_source="feed" 且 config 未指定 → feed。"""
        harness.write_settings({"data_source": "feed"})
        rec = harness.run(_mock_config())
        assert harness.counts_["feed"] == 2
        assert harness.counts_["tencent"] == 0
        assert rec["data_source"] == "feed"

    def test_config_overrides_settings(self, harness):
        """config 显式 data_source 优先于 settings。"""
        harness.write_settings({"data_source": "feed"})
        rec = harness.run(_mock_config(data_source="tencent"))
        assert harness.counts_["tencent"] == 2
        assert harness.counts_["feed"] == 0
        assert rec["data_source"] == "tencent"

    def test_invalid_data_source_raises(self, harness):
        """非法 data_source 值抛 ValueError（白名单语义；血缘字段不失真）。"""
        with pytest.raises(ValueError, match="data_source"):
            harness.run(_mock_config(data_source="Feed"))
        # 校验在取数与日志之前：无任何取数调用
        assert harness.counts_["tencent"] == 0
        assert harness.counts_["feed"] == 0

    def test_settings_malformed_json_raises(self, harness):
        """settings.json 损坏时回测显式失败（F18：不静默降级）。"""
        bs.SETTINGS_P.parent.mkdir(parents=True, exist_ok=True)
        bs.SETTINGS_P.write_text("{broken", encoding="utf-8")
        with pytest.raises(Exception):
            harness.run(_mock_config())
