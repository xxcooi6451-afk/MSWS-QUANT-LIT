"""tests/contracts/test_m3_legacy_retirement.py

M3 退役契约（V2.1_Legacy迁移方案.md §4：legacy 引擎标 @deprecated_reference，
只在 golden 中使用；永不删除 run_engine）。

锁定语义：
  1. quant/backtest/legacy_engine 是唯一对外退役入口，
     带 LEGACY_STATUS == "DEPRECATED_REFERENCE_ONLY"
  2. run_legacy 每次调用发 DeprecationWarning，且结果与 core.run_engine 一致
     （标注退役 ≠ 行为变更，IFC §10 红线不破）
  3. `_core.run_engine(` 直接调用点全仓库白名单收敛：
     仅 golden 生成器 / M1 双轨工具 / legacy_engine 封装 / 测试 mock
  4. svc 两条路径（_run_legacy / _run_dual_track）均经由 run_legacy（静态断言）
"""
from __future__ import annotations

import re
import sys
import warnings
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "deploy"))

import core  # noqa: E402

from quant.backtest import legacy_engine  # noqa: E402

# `run_engine(` 直接调用点的合法宿主（除 core.py 自身定义外）
_RUN_ENGINE_WHITELIST = {
    "quant/backtest/legacy_engine.py",      # 退役封装（唯一运行时入口）
    "quant/services/backtest_service.py",   # 内部调用 _core 允许间接（见下方静态断言应无）
    "tests/golden/run_golden.py",           # golden 双基线生成器
    "tools/m1_dual_track_verify.py",        # M1 双轨验证工具
    "tests/integration/test_p0_10_integration.py",  # 测试内 mock 定义
    "tests/contracts/test_m3_legacy_retirement.py",  # 本契约测试的受控对账调用
}


def _bars_signals():
    bars = [
        {"date": f"2024-01-{i:02d}", "open": 10.0 + i, "high": 11.0 + i,
         "low": 9.0 + i, "close": 10.5 + i, "volume": 1e6}
        for i in range(1, 6)
    ]
    signals = [1, 0, 1, 1, 0]
    return bars, signals


class TestM3DeprecationMarker:
    def test_status_marker(self):
        assert legacy_engine.LEGACY_STATUS == "DEPRECATED_REFERENCE_ONLY"

    def test_run_legacy_emits_deprecation_warning(self):
        bars, signals = _bars_signals()
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            legacy_engine.run_legacy(bars, signals, 100000.0, 0.0003, 0.001)
        assert any(issubclass(x.category, DeprecationWarning) for x in w)

    def test_run_legacy_identical_to_core_reference(self):
        """退役标注不得改变结果（golden 对账依赖）。"""
        bars, signals = _bars_signals()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            nav_w, tr_w = legacy_engine.run_legacy(
                bars, signals, 100000.0, 0.0003, 0.001)
        nav_r, tr_r = core.run_engine(bars, signals, 100000.0, 0.0003, 0.001)
        assert nav_w == pytest.approx(nav_r)
        assert tr_w == tr_r

    def test_core_run_engine_not_deleted(self):
        """M3 护栏：run_engine 永不删除（golden 基线依赖）。"""
        assert callable(core.run_engine)


class TestM3CallsiteWhitelist:
    """全仓库直接 `run_engine(` 调用点只许出现在白名单文件。"""

    def test_run_engine_callsites_whitelisted(self):
        pattern = re.compile(r"run_engine\(")
        offenders = []
        for py in list(ROOT.glob("quant/**/*.py")) + \
                  list(ROOT.glob("deploy/**/*.py")) + \
                  list(ROOT.glob("tests/**/*.py")) + \
                  list(ROOT.glob("tools/**/*.py")):
            rel = py.relative_to(ROOT).as_posix()
            if rel == "deploy/core.py":  # 定义处
                continue
            for ln, line in enumerate(py.read_text(
                    encoding="utf-8").splitlines(), 1):
                if pattern.search(line) and "def run_engine" not in line:
                    if rel not in _RUN_ENGINE_WHITELIST:
                        offenders.append(f"{rel}:{ln}")
        assert offenders == [], f"M3 违例：run_engine 直接调用点超白名单：{offenders}"

    def test_svc_legacy_paths_route_via_run_legacy(self):
        """BacktestService 的 legacy/双轨路径必须经由 run_legacy（可审计单入口）。"""
        facade_src = (ROOT / "quant" / "services" / "backtest_service.py").read_text(
            encoding="utf-8")
        execution_src = (ROOT / "quant" / "services" /
            "backtest_service_execution.py").read_text(encoding="utf-8")
        steps_src = (ROOT / "quant" / "services" /
            "backtest_service_execution_steps.py").read_text(encoding="utf-8")

        # svc 中不得残留直接 `_core.run_engine(` 调用
        assert "_core.run_engine(" not in facade_src
        assert "_core.run_engine(" not in execution_src
        assert "_core.run_engine(" not in steps_src
        # legacy 与 dual_track 各自一次，且都经由退役封装入口。
        legacy_calls = re.findall(r"(?<![.\w])run_legacy\(", execution_src)
        legacy_calls += re.findall(r"(?<![.\w])run_legacy\(", steps_src)
        assert len(legacy_calls) == 2
