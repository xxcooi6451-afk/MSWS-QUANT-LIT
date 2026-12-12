"""把训练好的裁判挂进组合引擎的风控链。

用法（在 service / 脚本层调用，引擎保持纯执行层）::

    config = spec_to_strategy_config(spec, bars_map)
    attach_ump_risk_chain(config, model_path="ump.json", bars_map=bars_map)
    result = PortfolioEngine().run(context=ctx, strategy_config=config)
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .dataset import build_feature_table
from .main import UmpMain
from .plugin import UmpRiskPlugin

if TYPE_CHECKING:  # pragma: no cover - 仅用于类型标注
    from .committee import UmpCommittee
    from .features import FeatureConfig


def load_ump_model(path: str | Path) -> UmpMain | UmpCommittee:
    """按产物形态加载裁判：目录（综合裁决）或单文件（主裁 JSON）。

    ``list_ump_models()`` 会把综合裁决**目录**暴露给前端，因此这里必须
    能识别目录并走 :meth:`UmpCommittee.load`，否则 UI 下拉里选了
    committee 会在加载时报 ``IsADirectoryError``。
    """
    target = Path(path)
    if target.is_dir():
        from .committee import UmpCommittee

        return UmpCommittee.load(target)
    return UmpMain.load(target)


def _resolve_feature_config(
    model: Any,
    feature_config: FeatureConfig | None,
) -> FeatureConfig | None:
    if feature_config is not None:
        return feature_config
    main = model if isinstance(model, UmpMain) else getattr(model, "main", None)
    return main.config.feature_config if main is not None else None


def attach_ump_risk_chain(
    strategy_config: dict[str, Any],
    *,
    model_path: str | Path,
    bars_map: Mapping[str, Sequence[Mapping[str, Any]]],
    feature_config: FeatureConfig | None = None,
    extra_plugins: Sequence[Any] = (),
) -> dict[str, Any]:
    """加载裁判模型（主裁或综合裁决）+ 预算特征表，并写入 ``risk_chain``。

    已有 ``risk_chain`` 时把裁判**追加**到链尾（先跑硬性风控，再跑裁判）。
    未显式指定特征配置时，使用主裁模型持久化的窗口配置。
    """
    model = load_ump_model(model_path)
    feature_config = _resolve_feature_config(model, feature_config)
    feature_table = build_feature_table(bars_map, feature_config)
    plugin = UmpRiskPlugin(model, feature_table)

    chain: list[Any] = []
    existing = strategy_config.get("risk_chain")
    if existing is not None:
        chain.extend(existing if isinstance(existing, (list, tuple)) else [existing])
    chain.extend(extra_plugins)
    chain.append(plugin)
    strategy_config["risk_chain"] = chain
    info: dict[str, Any] = {
        "model_path": str(model_path),
        "features": len(feature_table),
    }
    if isinstance(model, UmpMain):
        info["kind"] = "main"
        info["blocked_clusters"] = sorted(model._block_clusters)
    else:
        info["kind"] = "committee"
        info["mode"] = model.mode
        info["parts"] = [
            name for name, part in
            (("main", model.main), ("edges", model.edges), ("meta", model.meta))
            if part is not None
        ]
    strategy_config["ump"] = info
    return strategy_config


def make_signal_blocker(
    model: Any,
    bars: Sequence[Mapping[str, Any]],
    *,
    security_id: str,
    feature_config: FeatureConfig | None = None,
) -> Any:
    """把裁判接到信号层：返回 ``block(index) -> bool``。

    供 :func:`quant.backtest.strategy_validation.validate_strategy` 的
    ``ump_block`` 参数使用（信号层代理：被拦的买单退化为「不动作」）。
    特征表按整段 ``bars`` 预算一次；第 i 根的特征窗口只看 ``bars[:i+1]``，
    因此该拦截器结构上不可能前视。缺失特征时放行（与插件 fail-open 一致）。
    未显式指定特征配置时，使用主裁模型持久化的窗口配置。
    """
    feature_config = _resolve_feature_config(model, feature_config)
    feature_table = build_feature_table({security_id: bars}, feature_config)

    def block(index: int) -> bool:
        features = feature_table.get((security_id, bars[index]["date"]))
        return bool(features is not None and model.decide(features).block)

    return block


def default_model_dir() -> Path:
    """默认的裁判模型目录（``data/ump``）。"""
    return Path(__file__).resolve().parents[2] / "data" / "ump"


def list_ump_models(directory: str | Path | None = None) -> list[dict[str, Any]]:
    """扫描模型目录，列出可供回测选用的裁判模型。

    支持两种产物：综合裁决目录（含 ``manifest.json``）与单主裁 JSON。
    每个模型会附带登记表结论（``registered`` / ``proven`` / 样本外指标）——
    未登记的模型 ``proven`` 为 ``None``（未知 ≠ 已认证）。登记表缺失或损坏
    时只是不带结论，不影响模型列举。
    """
    import json

    from .registry import default_registry_path

    base = Path(directory) if directory is not None else default_model_dir()
    if not base.exists():
        return []
    models: list[dict[str, Any]] = []
    for manifest in sorted(base.glob("*/manifest.json")):
        try:
            payload = json.loads(manifest.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        models.append({
            "name": manifest.parent.name,
            "path": str(manifest.parent),
            "kind": "committee",
            "mode": payload.get("mode", "any"),
            "parts": [k for k in ("main", "edges", "meta") if payload.get(k)],
        })
    for path in sorted(base.glob("*.json")):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        models.append({
            "name": path.stem,
            "path": str(path),
            "kind": "main",
            "mode": "any",
            "blocked_clusters": payload.get("block_clusters", []),
        })
    return _annotate_with_registry(models, default_registry_path())


def _annotate_with_registry(
    models: list[dict[str, Any]], registry_path: str | Path,
) -> list[dict[str, Any]]:
    """给扫描结果附上登记表结论（按登记名或产物路径匹配）。"""
    from quant.exceptions import ConfigurationError

    from .registry import UmpModelRegistry

    try:
        registry = UmpModelRegistry.load(registry_path)
    except (OSError, ValueError, ConfigurationError):
        registry = None

    for model in models:
        entry = (registry.find(model["name"], path=model.get("path"))
                 if registry is not None else None)
        if entry is None:
            model["registered"] = False
            model["proven"] = None
            continue
        out_of_sample = entry.get("out_of_sample") or {}
        model["registered"] = True
        model["proven"] = bool(entry.get("proven"))
        model["train_size"] = entry.get("train_size", 0)
        model["test_size"] = entry.get("test_size", 0)
        model["pnl_delta"] = out_of_sample.get("pnl_delta")
        model["block_precision"] = out_of_sample.get("block_precision")
    return models


__all__ = [
    "attach_ump_risk_chain",
    "default_model_dir",
    "list_ump_models",
    "load_ump_model",
    "make_signal_blocker",
]
