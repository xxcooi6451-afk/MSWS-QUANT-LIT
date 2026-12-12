"""策略基类：所有策略共享元数据 schema、参数校验、信号生成骨架。

P0 设计原则：
  - 每个策略是一个纯函数模块（无状态）
  - METADATA 字典统一描述策略属性（前端可读）
  - signals() 是唯一对外接口
  - 自带单元测试 fixture
"""
from __future__ import annotations

from collections.abc import Callable
from typing import Any, Protocol, TypedDict, TypeVar

# Type variable for decorated function
_F = TypeVar("_F", bound=Callable[..., list[int]])


class StrategyMetadata(TypedDict, total=False):
    """策略元信息 schema。"""
    name: str                    # 中文名
    name_en: str                 # 英文名（前端国际化）
    category: str                # trend / mean_reversion / risk
    description: str             # 一句话描述
    suitable: list[str]          # 适用场景
    avoid: list[str]             # 不适用场景
    default_params: dict[str, Any]         # 默认参数
    param_ranges: dict[str, Any]           # 推荐参数范围（前端 slider 用）
    risk_level: str              # low / medium / high


# ── 元数据装饰器 ──────────────────────────────────────────────────────────────

class _DecoratedStrategy(Protocol):
    """Protocol for a decorated strategy function with METADATA attribute."""
    def __call__(self, bars: list[dict[str, float]], params: dict[str, Any] | None = None) -> list[int]: ...
    METADATA: StrategyMetadata | None


def strategy(category: str,
             name: str,
             name_en: str,
             description: str,
             suitable: list[str],
             avoid: list[str],
             risk_level: str = "medium",
             *,
             default_params: dict[str, Any] | None = None,
             param_ranges: dict[str, Any] | None = None) -> Callable[[_F], _DecoratedStrategy]:
    """策略元数据装饰器。

    用法：
        @strategy(category="trend", name="双均线", name_en="Dual MA",
                  description="...", suitable=["趋势市"], avoid=["震荡市"])
        def signals(bars: list[dict[str, float]], params: dict[str, Any] | None = None) -> list[int]:
            ...

        # signals 自动获得 METADATA 属性
        print(signals.METADATA)
    """
    def decorator(fn: _F) -> _DecoratedStrategy:
        # 显式传参优先；否则从函数所在模块取模块级 DEFAULT_PARAMS / PARAM_RANGES。
        # 不再用 endswith('_PARAMS') 的宽泛扫描，避免误拾无关字典。
        fn_globals = getattr(fn, '__globals__', {})
        fn.METADATA = {  # type: ignore[attr-defined]
            "name": name,
            "name_en": name_en,
            "category": category,
            "description": description,
            "suitable": suitable,
            "avoid": avoid,
            "risk_level": risk_level,
            "default_params": default_params if default_params is not None
                else fn_globals.get('DEFAULT_PARAMS', {}),
            "param_ranges": param_ranges if param_ranges is not None
                else fn_globals.get('PARAM_RANGES', {}),
        }
        return fn  # type: ignore[return-value]
    return decorator


def make_default_metadata(category: str,
                          name: str,
                          name_en: str,
                          description: str,
                          suitable: list[str],
                          avoid: list[str],
                          risk_level: str = "medium") -> StrategyMetadata:
    """构造标准 METADATA（不依赖装饰器的场景使用，例如风控层）。"""
    return {
        "name": name,
        "name_en": name_en,
        "category": category,
        "description": description,
        "suitable": suitable,
        "avoid": avoid,
        "risk_level": risk_level,
        "default_params": {},
        "param_ranges": {},
    }
