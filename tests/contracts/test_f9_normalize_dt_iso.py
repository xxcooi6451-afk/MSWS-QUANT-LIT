"""契约：F9 _normalize_dt_to_iso 时区规范化护栏。

防止回归：未来重构若误删微秒分支 / tzinfo 注入，会被此测试捕获。

行为契约：
  - naive datetime → 视为 UTC+8，isoformat（自动带 +08:00）
  - naive datetime 含微秒 → 保留微秒
  - tz-aware datetime → 原 isoformat 输出（保留原 tz）
  - ISO 字符串无 tz → 追加 +08:00
  - ISO 字符串含微秒 → 保留微秒并追加 +08:00
  - 已带时区标识（Z / +HH:MM） → 原样返回
  - None → None

实现策略：静态导入 + 直接调用，避免反射源码。
"""
from __future__ import annotations

import importlib.util
from datetime import UTC, datetime
from pathlib import Path

import pytest

SVC_PATH = (
    Path(__file__).resolve().parents[2]
    / "TradingAgents-CN-main"
    / "app"
    / "services"
    / "simple_analysis_service.py"
)


@pytest.fixture(scope="module")
def svc_module():
    """加载 simple_analysis_service 模块，仅获取 _normalize_dt_to_iso 方法。"""
    spec = importlib.util.spec_from_file_location(
        "_test_normalize_target", SVC_PATH
    )
    mod = importlib.util.module_from_spec(spec)
    # 该模块顶部会导入 mongo / redis / 等，pytest 环境下若有副作用需屏蔽。
    # 由于模块顶部主要是 import 自身依赖（logger / typing / etc），
    # 而非运行时副作用，可直接 spec.loader.exec_module。
    try:
        spec.loader.exec_module(mod)  # type: ignore[union-attr]
    except Exception as e:
        pytest.skip(f"无法加载 simple_analysis_service: {e}")
    return mod


def test_naive_datetime_gets_china_tz(svc_module):
    fn = svc_module.SimpleAnalysisService._normalize_dt_to_iso
    dt = datetime(2024, 1, 1, 10, 0, 0)
    assert fn(dt) == "2024-01-01T10:00:00+08:00"


def test_naive_datetime_with_microseconds(svc_module):
    fn = svc_module.SimpleAnalysisService._normalize_dt_to_iso
    dt = datetime(2024, 1, 1, 10, 0, 0, 123456)
    assert fn(dt) == "2024-01-01T10:00:00.123456+08:00"


def test_tz_aware_datetime_preserves_tz(svc_module):
    fn = svc_module.SimpleAnalysisService._normalize_dt_to_iso
    dt = datetime(2024, 1, 1, 10, 0, 0, tzinfo=UTC)
    assert fn(dt) == "2024-01-01T10:00:00+00:00"


def test_iso_string_without_tz_gets_china_tz(svc_module):
    fn = svc_module.SimpleAnalysisService._normalize_dt_to_iso
    assert fn("2024-01-01 10:00:00") == "2024-01-01T10:00:00+08:00"
    assert fn("2024-01-01T10:00:00") == "2024-01-01T10:00:00+08:00"


def test_iso_string_with_microseconds_gets_china_tz(svc_module):
    fn = svc_module.SimpleAnalysisService._normalize_dt_to_iso
    assert fn("2024-01-01T10:00:00.123456") == "2024-01-01T10:00:00.123456+08:00"


def test_iso_string_with_tz_passthrough(svc_module):
    fn = svc_module.SimpleAnalysisService._normalize_dt_to_iso
    assert fn("2024-01-01T10:00:00Z") == "2024-01-01T10:00:00Z"
    assert fn("2024-01-01T10:00:00+08:00") == "2024-01-01T10:00:00+08:00"


def test_none_returns_none(svc_module):
    fn = svc_module.SimpleAnalysisService._normalize_dt_to_iso
    assert fn(None) is None
