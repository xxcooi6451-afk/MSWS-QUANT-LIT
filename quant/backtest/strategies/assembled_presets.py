"""预置装配策略加载（deploy/assembled_strategies.json + 内置默认）。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from quant.exceptions import ConfigurationError

from .adapters import make_entry, make_exit, make_overlay
from .risk.atr_stop import apply_atr_stop
from .risk.chandelier_exit import apply_chandelier_exit
from .risk.regime_filter import apply_regime_filter
from .spec import StrategySpec
from .spec_codec import spec_from_dict, spec_to_dict


def default_assembled_path() -> Path:
    return Path(__file__).resolve().parents[3] / "deploy" / "assembled_strategies.json"


def _builtin_presets() -> dict[str, dict[str, Any]]:
    """三套可跑模板：双 entry 加权、均值回归+regime、多策略配权书。"""
    trend_blend = StrategySpec(
        name="trend_blend",
        style="trend",
        entries=(
            make_entry("macd_zero", weight=0.6, min_history=40),
            make_entry("breakout", weight=0.4, min_history=40),
        ),
        exits=(make_exit("stop_loss"),),
        overlays=(
            make_overlay(
                apply_atr_stop, {"atr_period": 14, "multiplier": 2.0}, name="atr_stop"
            ),
            make_overlay(
                apply_chandelier_exit,
                {"atr_period": 22, "multiplier": 3.0},
                name="chandelier_exit",
            ),
        ),
        cash=1_000_000.0,
    )
    mean_revert_guarded = StrategySpec(
        name="mean_revert_guarded",
        style="mean_reversion",
        entries=(make_entry("zscore_revert", weight=1.0, min_history=30),),
        exits=(make_exit("stop_loss"),),
        overlays=(
            make_overlay(
                apply_regime_filter, {"vol_ceiling": 0.035}, name="regime_filter"
            ),
        ),
        cash=1_000_000.0,
    )
    book_a = StrategySpec(
        name="book_trend_leg",
        style="trend",
        entries=(make_entry("donchian_trend", weight=1.0, min_history=40),),
        exits=(make_exit("chandelier_exit"),),
        cash=700_000.0,
    )
    book_b = StrategySpec(
        name="book_revert_leg",
        style="mean_reversion",
        entries=(make_entry("keltner_revert", weight=1.0, min_history=30),),
        exits=(make_exit("stop_loss"),),
        cash=300_000.0,
    )
    return {
        "trend_blend": {
            "kind": "single",
            "spec": spec_to_dict(trend_blend),
            "desc": "macd_zero+breakout 双买入加权，叠加 ATR/吊灯止损",
        },
        "mean_revert_guarded": {
            "kind": "single",
            "spec": spec_to_dict(mean_revert_guarded),
            "desc": "zscore 回归 + regime 过滤压制高波动开仓",
        },
        "multi_strategy_book": {
            "kind": "book",
            "strategies": [
                {"spec": spec_to_dict(book_a), "weight": 0.7},
                {"spec": spec_to_dict(book_b), "weight": 0.3},
            ],
            "desc": "唐奇安趋势腿 70% + 肯特纳回归腿 30%",
        },
    }


def load_assembled_catalog(path: str | Path | None = None) -> dict[str, dict[str, Any]]:
    """合并内置模板与文件覆盖（文件同名覆盖内置）。"""
    catalog = dict(_builtin_presets())
    target = Path(path) if path is not None else default_assembled_path()
    if target.exists():
        raw = json.loads(target.read_text(encoding="utf-8"))
        items = raw.get("items") if isinstance(raw, dict) else raw
        if isinstance(items, list):
            for item in items:
                name = str(item.get("name") or "")
                if name:
                    catalog[name] = item
        elif isinstance(items, dict):
            catalog.update(items)
    return catalog


def list_preset_summaries(path: str | Path | None = None) -> list[dict[str, Any]]:
    out = []
    for name, item in load_assembled_catalog(path).items():
        kind = item.get("kind", "single")
        summary: dict[str, Any] = {
            "name": name,
            "kind": kind,
            "desc": item.get("desc", ""),
            "passed": True,
        }
        if kind == "book":
            legs = item.get("strategies") or []
            summary["strategy_weights"] = [
                {
                    "name": (leg.get("spec") or {}).get("name"),
                    "weight": leg.get("weight"),
                }
                for leg in legs
            ]
            summary["entries"] = []
            summary["exits"] = []
        else:
            spec = item.get("spec") or {}
            summary["style"] = spec.get("style")
            summary["entries"] = [
                {
                    "name": e.get("name") or e.get("key"),
                    "weight": e.get("weight", 1.0),
                    "key": e.get("key"),
                }
                for e in (spec.get("entries") or [])
            ]
            summary["exits"] = [
                e.get("name") or e.get("key") for e in (spec.get("exits") or [])
            ]
            summary["overlays"] = [
                e.get("name") or e.get("key") for e in (spec.get("overlays") or [])
            ]
        out.append(summary)
    return out


def resolve_assembled(
    *,
    assembled_name: str | None = None,
    spec_payload: dict[str, Any] | None = None,
    strategy_weights: list[dict[str, Any]] | None = None,
    path: str | Path | None = None,
) -> tuple[StrategySpec | None, list[tuple[StrategySpec, float]] | None]:
    """解析装配配置。

    Returns:
        (single_spec, weighted_book) 二者其一非空。
    """
    if strategy_weights:
        book: list[tuple[StrategySpec, float]] = []
        for leg in strategy_weights:
            weight = float(leg.get("weight", 0))
            if weight <= 0:
                raise ConfigurationError("strategy_weights.weight 必须为正")
            if "spec" in leg:
                book.append((spec_from_dict(leg["spec"]), weight))
            elif "name" in leg:
                single, nested = resolve_assembled(
                    assembled_name=str(leg["name"]), path=path
                )
                if nested is not None:
                    raise ConfigurationError("装配书的腿不能再嵌套 book")
                if single is None:
                    raise ConfigurationError(f"未知装配策略: {leg['name']!r}")
                book.append((single, weight))
            else:
                raise ConfigurationError("strategy_weights 项需要 spec 或 name")
        return None, book

    if spec_payload is not None:
        return spec_from_dict(spec_payload), None

    if assembled_name:
        catalog = load_assembled_catalog(path)
        item = catalog.get(assembled_name)
        if item is None:
            # 回退到 validated registry
            try:
                from .validated_registry import build_assembled_strategy

                return build_assembled_strategy(assembled_name, path), None
            except ConfigurationError as exc:
                raise ConfigurationError(f"未知装配策略: {assembled_name!r}") from exc
        if item.get("kind") == "book":
            book = []
            for leg in item.get("strategies") or []:
                book.append((spec_from_dict(leg["spec"]), float(leg["weight"])))
            return None, book
        return spec_from_dict(item["spec"]), None

    raise ConfigurationError(
        "assembled 需要 assembled_name / spec / strategy_weights 之一"
    )


def save_assembled_item(
    item: dict[str, Any], *, path: str | Path | None = None
) -> Path:
    """追加或覆盖一条装配模板到 JSON 文件。"""
    target = Path(path) if path is not None else default_assembled_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    name = str(item.get("name") or "").strip()
    if not name:
        raise ConfigurationError("assembled item.name 必填")
    # round-trip 校验
    if item.get("kind") == "book":
        for leg in item.get("strategies") or []:
            spec_from_dict(leg["spec"])
            if float(leg.get("weight", 0)) <= 0:
                raise ConfigurationError("book weight 必须为正")
    else:
        spec_from_dict(item.get("spec") or {})

    catalog: dict[str, Any] = {}
    if target.exists():
        raw = json.loads(target.read_text(encoding="utf-8"))
        existing = raw.get("items") if isinstance(raw, dict) else raw
        if isinstance(existing, list):
            for row in existing:
                if row.get("name"):
                    catalog[str(row["name"])] = row
        elif isinstance(existing, dict):
            catalog = dict(existing)
    catalog[name] = item
    payload = {"items": list(catalog.values())}
    target.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return target


__all__ = [
    "default_assembled_path",
    "load_assembled_catalog",
    "list_preset_summaries",
    "resolve_assembled",
    "save_assembled_item",
]
