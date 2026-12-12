"""StrategySpec JSON codec — 按 registry / overlay 名引用，禁止 pickle。"""
from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, Union

from quant.exceptions import ConfigurationError

from .adapters import make_entry, make_exit, make_overlay
from .spec import OverlayFn, OverlaySpec, SizingSpec, StrategySpec

if TYPE_CHECKING:
    from .legacy import SignalFn
    from ._base import _DecoratedStrategy


def _overlay_registry() -> dict[str, OverlayFn]:
    from .risk.atr_stop import apply_atr_stop
    from .risk.chandelier_exit import apply_chandelier_exit
    from .risk.regime_filter import apply_regime_filter

    return {
        "atr_stop": apply_atr_stop,
        "chandelier_exit": apply_chandelier_exit,
        "regime_filter": apply_regime_filter,
    }


from typing import Union, Callable
if TYPE_CHECKING:
    from ._base import _DecoratedStrategy
    SignalFnOrDecorated = Union[SignalFn, _DecoratedStrategy, Callable[[list[dict[str, float]], dict[str, Any] | None], list[int]]]


def _signal_key(fn: SignalFnOrDecorated) -> str:
    from .registry import STRATEGIES

    for key, registered in STRATEGIES.items():
        if registered is fn:
            return key
    raise ConfigurationError("信号函数未注册，无法序列化 StrategySpec")


def _overlay_key(fn: OverlayFn) -> str:
    for key, registered in _overlay_registry().items():
        if registered is fn:
            return key
    raise ConfigurationError("overlay 函数未注册，无法序列化")


def _sizing_to_dict(sizing: SizingSpec | None) -> dict[str, Any] | None:
    if sizing is None:
        return None
    return {
        "mode": sizing.mode,
        "fraction": sizing.fraction,
        "lot_size": sizing.lot_size,
        "cash_buffer": sizing.cash_buffer,
        "target_vol": sizing.target_vol,
        "vol_lookback": sizing.vol_lookback,
        "min_scale": sizing.min_scale,
        "max_scale": sizing.max_scale,
    }


def _sizing_from_dict(payload: Mapping[str, Any] | None) -> SizingSpec | None:
    if payload is None:
        return None
    return SizingSpec(**dict(payload))


def spec_to_dict(spec: StrategySpec) -> dict[str, Any]:
    """把 StrategySpec 编成可 JSON 存档的字典（函数 → 注册名）。"""
    entries = [
        {
            "key": _signal_key(entry.signals),
            "name": entry.name,
            "params": dict(entry.params),
            "weight": entry.weight,
            "direction": entry.direction,
            "min_history": entry.min_history,
            "sizing": _sizing_to_dict(entry.sizing),
            "private_exits": [
                {
                    "key": _signal_key(x.signals),
                    "name": x.name,
                    "params": dict(x.params),
                }
                for x in entry.private_exits
            ],
        }
        for entry in spec.entries
    ]
    exits = [
        {"key": _signal_key(x.signals), "name": x.name, "params": dict(x.params)}
        for x in spec.exits
    ]
    overlays = [
        {
            "key": _overlay_key(overlay.apply),
            "name": overlay.name,
            "params": dict(overlay.params),
        }
        for overlay in spec.overlays
    ]
    return {
        "name": spec.name,
        "style": spec.style,
        "cash": spec.cash,
        "entries": entries,
        "exits": exits,
        "overlays": overlays,
        "sizing": _sizing_to_dict(spec.sizing),
    }


def spec_from_dict(payload: Mapping[str, Any]) -> StrategySpec:
    """从字典重建 StrategySpec；未知注册名抛 ConfigurationError。"""
    if not isinstance(payload, Mapping):
        raise ConfigurationError("spec 必须是对象")
    name = str(payload.get("name") or "").strip()
    style = str(payload.get("style") or "").strip()
    raw_entries = payload.get("entries") or ()
    if not name or not style:
        raise ConfigurationError("spec.name / spec.style 必填")
    if not raw_entries:
        raise ConfigurationError("spec.entries 不能为空")

    from .registry import STRATEGIES

    entries = []
    for item in raw_entries:
        key = str(item.get("key") or "")
        if key not in STRATEGIES:
            raise ConfigurationError(f"未注册的策略: {key!r}")
        private = tuple(
            make_exit(str(x["key"]), x.get("params"), name=x.get("name"))
            for x in (item.get("private_exits") or ())
        )
        entries.append(
            make_entry(
                key,
                item.get("params"),
                name=item.get("name"),
                weight=float(item.get("weight", 1.0)),
                direction=float(item.get("direction", 1.0)),
                min_history=int(item.get("min_history", 60)),
                private_exits=private,
                sizing=_sizing_from_dict(item.get("sizing")),
            )
        )

    exits = tuple(
        make_exit(str(item["key"]), item.get("params"), name=item.get("name"))
        for item in (payload.get("exits") or ())
    )

    overlay_fns = _overlay_registry()
    overlays: list[OverlaySpec] = []
    for item in payload.get("overlays") or ():
        key = str(item.get("key") or "")
        if key not in overlay_fns:
            known = ", ".join(sorted(overlay_fns))
            raise ConfigurationError(
                f"未注册的 overlay: {key!r}；可用: {known}"
            )
        overlays.append(
            make_overlay(
                overlay_fns[key],
                item.get("params"),
                name=str(item.get("name") or key),
            )
        )

    return StrategySpec(
        name=name,
        style=style,
        entries=tuple(entries),
        exits=exits,
        overlays=tuple(overlays),
        sizing=_sizing_from_dict(payload.get("sizing")),
        cash=float(payload.get("cash", 1_000_000.0)),
    )


__all__ = ["spec_to_dict", "spec_from_dict"]
