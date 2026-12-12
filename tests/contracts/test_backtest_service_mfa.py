"""BacktestService MFA 归因集成契约测试（W6）。

守护原则：
  1. run_with_attribution 走通（DataProvider 不可用时走合成 fallback）
  2. 返回字典含 attribution / attribution_paths
  3. 三个报告文件存在（dashboard / report / json）
  4. attribution.summary.cumulative_alpha 是 float
  5. attach_to_run=True 时 .attribution.json 文件存在且合法
  6. 归因失败不阻断主回测
  7. 顶层 run_with_attribution 便捷函数可调用
"""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "deploy"))

# ── Mock 数据（100 天）───────────────────────────────────────────────────────

_MOCK_BARS_100 = []
for i in range(100):
    d = 2 + i // 5   # weekday offset to avoid weekends roughly
    date = f"2018-01-{d:02d}" if d <= 31 else f"2018-02-{(d-31):02d}" if d <= 59 else f"2018-03-{(d-59):02d}"
    _MOCK_BARS_100.append({
        "date": date,
        "open": 100.0 + i,
        "close": 101.0 + i,
        "high": 102.0 + i,
        "low": 99.0 + i,
        "volume": 1000000 + i * 1000,
    })


def _mock_config():
    return {
        "code": "sh600519",
        "start": "2018-01-01",
        "end": "2018-12-31",
        "type": "ma_cross",
        "params": {"short": 5, "long": 20},
        "cash": 100000.0,
        "fee": 0.0003,
        "slippage": 0.001,
        "strategy_name": "双均线 5/20",
        "submit_to_store": False,
        "data_source": "tencent",
    }


# ── Mock Core ─────────────────────────────────────────────────────────────────

class _MockCore:
    @staticmethod
    def norm_code(c):
        c = (c or "").strip().lower()
        if not c:
            return ""
        return c

    @staticmethod
    def tencent_klines(code, start, end):
        return _MOCK_BARS_100

    @staticmethod
    def signals_ma(closes, short, long_):
        return [0] * len(closes)

    @staticmethod
    def run_engine(bars, signals, cash0, fee, slip):
        nav = [{"date": b["date"], "value": cash0} for b in bars]
        return nav, []


# ── Fixture ───────────────────────────────────────────────────────────────────

@pytest.fixture
def patched_bs(tmp_path, monkeypatch):
    """带完整 mock 的 BacktestService（避免网络依赖）。"""
    monkeypatch.setitem(sys.modules, "core", _MockCore())
    mock_core = _MockCore()
    monkeypatch.setattr(
        "quant.services.backtest_service._core", mock_core)
    monkeypatch.setattr(
        "quant.backtest.strategy._core", mock_core)
    monkeypatch.setattr(
        "quant.backtest.legacy_engine._core", mock_core)

    # P1-2：tencent 分支经 provider._core 取数——替换 bs._core 引用不影响
    # provider 模块已捕获的 _core（全量会话下为 e2e 的 _OfflineCore 桩），
    # 必须 patch 该对象上的 tencent_klines 属性才能注入 mock 数据。
    import quant.data.provider as _prov_mod
    monkeypatch.setattr(
        _prov_mod._core, "tencent_klines", _MockCore.tencent_klines)

    import quant.services.backtest_service as bs
    monkeypatch.setattr(bs, "DB_PATH", str(tmp_path / "test.db"))
    monkeypatch.setattr(bs, "RUNS_D", str(tmp_path / "runs"))
    bs._instance = None

    # 强制合成因子（禁用 DataFeed）
    monkeypatch.setattr(
        "quant.backtest.multi_factor_engine.MultiFactorAttributionPipeline._fetch_factor_returns",
        lambda self: self._synthetic_factors(),
    )

    return bs


# ── 核心测试 ─────────────────────────────────────────────────────────────────

class TestRunWithAttributionCore:
    """run_with_attribution 核心契约。"""

    def test_returns_attribution_and_attribution_paths(self, patched_bs, tmp_path):
        """返回字典含 attribution 和 attribution_paths 两个顶层键。"""
        svc = patched_bs.BacktestService()
        result = svc.run_with_attribution(_mock_config(), attribution_dir=str(tmp_path / "attr"))

        assert "attribution" in result, "结果应含 attribution 键"
        assert "attribution_paths" in result, "结果应含 attribution_paths 键"

    def test_attribution_summary_has_cumulative_alpha_float(self, patched_bs, tmp_path):
        """attribution.summary.cumulative_alpha 是 float。"""
        svc = patched_bs.BacktestService()
        result = svc.run_with_attribution(_mock_config(), attribution_dir=str(tmp_path / "attr"))

        attr = result.get("attribution", {})
        assert "summary" in attr, f"attribution 应含 summary，当前 keys: {list(attr.keys())}"
        summary = attr["summary"]
        assert "cumulative_alpha" in summary, f"summary 应含 cumulative_alpha: {summary}"
        assert isinstance(summary["cumulative_alpha"], float), \
            f"cumulative_alpha 应为 float，实际为 {type(summary['cumulative_alpha'])}"

    def test_dashboard_path_is_string(self, patched_bs, tmp_path):
        """attribution_paths.dashboard 是 str 路径。"""
        svc = patched_bs.BacktestService()
        result = svc.run_with_attribution(_mock_config(), attribution_dir=str(tmp_path / "attr"))

        paths = result.get("attribution_paths", {})
        assert "dashboard" in paths
        assert isinstance(paths["dashboard"], str)
        assert len(paths["dashboard"]) > 0

    def test_report_path_is_string(self, patched_bs, tmp_path):
        """attribution_paths.report 是 str 路径。"""
        svc = patched_bs.BacktestService()
        result = svc.run_with_attribution(_mock_config(), attribution_dir=str(tmp_path / "attr"))

        paths = result.get("attribution_paths", {})
        assert "report" in paths
        assert isinstance(paths["report"], str)

    def test_json_path_is_string(self, patched_bs, tmp_path):
        """attribution_paths.json 是 str 路径。"""
        svc = patched_bs.BacktestService()
        result = svc.run_with_attribution(_mock_config(), attribution_dir=str(tmp_path / "attr"))

        paths = result.get("attribution_paths", {})
        assert "json" in paths
        assert isinstance(paths["json"], str)


class TestRunWithAttributionFiles:
    """报告文件存在性契约。"""

    def test_mfa_summary_json_exists_and_valid(self, patched_bs, tmp_path):
        """mfa_summary.json 存在且可解析为合法 JSON。"""
        svc = patched_bs.BacktestService()
        result = svc.run_with_attribution(_mock_config(), attribution_dir=str(tmp_path / "attr"))

        paths = result.get("attribution_paths", {})
        json_path = Path(paths.get("json", ""))
        assert json_path.exists(), f"mfa_summary.json 应存在: {json_path}"
        with open(json_path, encoding="utf-8") as f:
            data = json.load(f)
        assert "cumulative_alpha" in data
        assert isinstance(data["cumulative_alpha"], float)


class TestAttachToRun:
    """attach_to_run=True 时 .attribution.json 文件存在。"""

    def test_attribution_json_written_to_runs_dir(self, patched_bs, tmp_path):
        """attach_to_run=True → deploy/runs/<run_id>.json.attribution.json 存在。"""
        svc = patched_bs.BacktestService()
        result = svc.run_with_attribution(
            _mock_config(),
            attribution_dir=str(tmp_path / "attr"),
            attach_to_run=True,
        )

        run_id = result["id"]
        runs_dir = tmp_path / "runs"
        attr_json = runs_dir / f"{run_id}.json.attribution.json"
        assert attr_json.exists(), f"归因 JSON 应写入 runs 目录: {attr_json}"

        with open(attr_json, encoding="utf-8") as f:
            data = json.load(f)
        assert "summary" in data
        assert "cumulative_alpha" in data["summary"]

    def test_attach_to_run_false_no_extra_file_written(self, patched_bs, tmp_path):
        """attach_to_run=False → 不写 .attribution.json。"""
        svc = patched_bs.BacktestService()
        result = svc.run_with_attribution(
            _mock_config(),
            attribution_dir=str(tmp_path / "attr"),
            attach_to_run=False,
        )

        run_id = result["id"]
        runs_dir = tmp_path / "runs"
        attr_json = runs_dir / f"{run_id}.json.attribution.json"
        # 主回测 .json 存在，但 .attribution.json 不应存在
        assert (runs_dir / f"{run_id}.json").exists(), "主回测 JSON 应存在"
        # attach_to_run=False 时不应写额外文件
        assert not attr_json.exists(), \
            f"attach_to_run=False 时不应写 {attr_json}"


class TestErrorIsolation:
    """归因失败不阻断主回测。"""

    def test_pipeline_compute_exception_does_not_break_backtest(self, patched_bs, tmp_path, monkeypatch):
        """pipeline.compute 抛异常时主回测仍返回成功结果。"""
        # monkeypatch 让 pipeline.compute 抛异常
        from quant.backtest import multi_factor_engine as mfe

        def _raise(*args, **kwargs):
            raise RuntimeError("Synthetic MFA failure for testing")

        monkeypatch.setattr(mfe.MultiFactorAttributionPipeline, "compute", _raise)

        svc = patched_bs.BacktestService()
        result = svc.run_with_attribution(
            _mock_config(),
            attribution_dir=str(tmp_path / "attr"),
        )

        # 主回测应成功
        assert "id" in result, "主回测应成功"
        assert result.get("engine_version") == "next_open", "应为 V2 引擎"
        # attribution 应含错误标记
        assert "attribution" in result
        assert "error" in result["attribution"], \
            "归因失败时 attribution 应含 error 键"


class TestFactorReturnsInjection:
    """预计算 factor_returns 注入验证。"""

    def test_injected_factor_returns_used_in_summary(self, patched_bs, tmp_path):
        """注入 factor_returns 时归因结果基于注入数据。"""
        svc = patched_bs.BacktestService()
        cfg = _mock_config()

        # 注入已知因子收益（100 天 + 有差异值避免完美共线性）
        dates = [f"2018-01-{d:02d}" for d in range(2, 22)]   # 20 天
        factor_returns = {
            "market":   {d: 0.001 + i * 0.0001 for i, d in enumerate(dates)},
            "size":     {d: 0.0001 * (i % 3) for i, d in enumerate(dates)},
            "value":    {d: 0.00005 * (2 - i % 3) for i, d in enumerate(dates)},
        }

        result = svc.run_with_attribution(
            cfg,
            factor_returns=factor_returns,
            attribution_dir=str(tmp_path / "attr"),
        )

        attr = result.get("attribution", {})
        assert "summary" in attr
        summary = attr["summary"]
        assert "cumulative_alpha" in summary
        assert isinstance(summary["cumulative_alpha"], float)
        # 因子数应为 3
        assert summary.get("factor_count") == 3


class TestTopLevelConvenienceFunction:
    """顶层 run_with_attribution 便捷函数。"""

    def test_convenience_function_callable(self, patched_bs, tmp_path):
        """quant.services.backtest_service.run_with_attribution 可调用。"""
        from quant.services.backtest_service import run_with_attribution as _top_level

        result = _top_level(
            _mock_config(),
            attribution_dir=str(tmp_path / "attr"),
        )

        assert "id" in result
        assert "attribution" in result
        assert "attribution_paths" in result

    def test_convenience_function_returns_same_keys(self, patched_bs, tmp_path):
        """便捷函数返回与 svc.run_with_attribution 一致的结构。"""
        from quant.services.backtest_service import run_with_attribution as _top_level

        svc = patched_bs.BacktestService()
        cfg = _mock_config()

        svc_result = svc.run_with_attribution(
            cfg, attribution_dir=str(tmp_path / "attr1"))
        func_result = _top_level(
            cfg, attribution_dir=str(tmp_path / "attr2"))

        # 两者都应有 attribution / attribution_paths
        assert "attribution" in func_result
        assert "attribution_paths" in func_result
        assert "attribution" in svc_result
        assert "attribution_paths" in svc_result


class TestSyntheticFallback:
    """DataProvider 不可用时走合成 fallback。"""

    def test_synthetic_fallback_used_when_no_factor_returns(self, patched_bs, tmp_path, monkeypatch):
        """factor_returns=None 时自动走合成，summary 有效。"""
        # 强制 synthetic path（通过禁用 DataFeed）
        monkeypatch.setattr(
            "quant.backtest.multi_factor_engine.MultiFactorAttributionPipeline._fetch_factor_returns",
            lambda self: self._synthetic_factors(),
        )

        svc = patched_bs.BacktestService()
        result = svc.run_with_attribution(
            _mock_config(),
            factor_returns=None,   # 不注入，走合成
            attribution_dir=str(tmp_path / "attr"),
        )

        attr = result.get("attribution", {})
        assert "error" not in attr, f"合成 fallback 应成功，错误: {attr}"
        summary = attr.get("summary", {})
        assert "cumulative_alpha" in summary
        assert isinstance(summary["cumulative_alpha"], float)
