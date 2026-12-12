"""Configuration and input-preparation helpers for BacktestService."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from quant.common.errors import ConfigurationError, QuantError
from quant.common.logging import log_event
from quant.data.allowed_sources import ALLOWED_DATA_SOURCES

# Re-export for compatibility (test expects this constant to be assigned here)
ALLOWED_DATA_SOURCES = ALLOWED_DATA_SOURCES

# Re-export for compatibility (test expects this constant to be defined here)
__all__ = ["ALLOWED_DATA_SOURCES"]


def json_load(path: str, default: Any) -> Any:
    try:
        with Path(path).open(encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        return default
    except QuantError as exc:
        log_event(
            level="error",
            module="backtest_service",
            event="json_load_quant_error",
            path=str(path),
            error=str(exc),
        )
        raise
    except Exception as exc:
        log_event(
            level="error",
            module="backtest_service",
            event="json_load_failed",
            path=str(path),
            error=str(exc),
        )
        raise


def json_save(path: str, obj: Any) -> None:
    path_obj = Path(path)
    # 安全：禁止路径穿越，检查是否包含 ..
    if ".." in path_obj.parts:
        raise ValueError(f"路径穿越被拒绝: {path}")
    path_obj.parent.mkdir(parents=True, exist_ok=True)
    with path_obj.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def parameter_hash(params: dict[str, Any]) -> str:
    from quant.backtest.hashes import parameter_hash as _parameter_hash

    return _parameter_hash(params)  # type: ignore[no-any-return]


def map_frontend_params(config: dict[str, Any]) -> dict[str, Any]:
    """Convert frontend percentage fields to internal *_rate fields."""
    cfg: dict[str, Any] = dict(config)
    if "fee" in cfg and "fee_rate" in cfg:
        raise ValueError("fee 与 fee_rate 同时出现，单位歧义")
    if "slippage" in cfg and "slippage_rate" in cfg:
        raise ValueError("slippage 与 slippage_rate 同时出现，单位歧义")
    if "fee" in cfg:
        cfg["fee_rate"] = float(f"{float(cfg.pop('fee')) / 100:.12g}")
    if "slippage" in cfg:
        cfg["slippage_rate"] = float(f"{float(cfg.pop('slippage')) / 100:.12g}")
    cfg.setdefault("fee_rate", 0.0003)
    cfg.setdefault("slippage_rate", 0.001)
    return cfg


def resolve_enforce_t1(config: dict[str, Any], profile: str) -> bool:
    if profile.lower() == "production":
        return True
    return bool(config.get("enforce_t1", False))


def resolve_price_limit_policy(config: dict[str, Any], profile: str) -> Any:
    """Resolve the price-limit policy by profile.

    默认启用涨跌停建模（涨停买不进 / 跌停卖不出）——这是现实口径，关掉会把
    一字板当可成交、系统性高估趋势类策略收益。

    - 显式传入策略对象 → 以其为准；
    - 显式传入 ``None`` / ``False`` → development 下关闭，production 下仍强制启用；
    - 未提供该键 → 默认启用。
    """
    from quant.policies import PriceLimitPolicy

    if "price_limit_policy" in config:
        explicit = config["price_limit_policy"]
        if explicit is None or explicit is False:
            if profile.lower() == "production":
                return PriceLimitPolicy(enabled=True)
            return None
        return explicit
    return PriceLimitPolicy(enabled=True)


def bars_sha256(bars: Any) -> str:
    from quant.backtest.hashes import bars_sha256 as _bars_sha256_func

    return _bars_sha256_func(bars)  # type: ignore[no-any-return]


def normalize_config(config: dict[str, Any]) -> dict[str, Any]:
    """Map canonical request keys to the legacy internal keys."""
    if not isinstance(config, dict):
        return config
    out = dict(config)
    pairs = (
        ("symbol", "code"),
        ("start_time", "start"),
        ("end_time", "end"),
        ("initial_cash", "cash"),
        ("strategy_type", "type"),
        ("strategy_params", "params"),
    )
    for canon, legacy in pairs:
        if out.get(legacy) in (None, "") and out.get(canon) not in (None, ""):
            out[legacy] = out[canon]
    exe_blk = out.pop("execution", None)
    if isinstance(exe_blk, dict):
        timing = exe_blk.get("timing")
        if timing and not out.get("engine_version"):
            out["engine_version"] = (
                "legacy" if timing in ("legacy", "same_bar_close") else timing
            )
    cost_blk = out.pop("cost", None)
    if isinstance(cost_blk, dict):
        for key, value in cost_blk.items():
            if value is not None and out.get(key) is None:
                out[key] = value
    if not out.get("engine_version") and out.get("execution_timing"):
        out["engine_version"] = out["execution_timing"]
    return out


def derive_seed(config: dict[str, Any]) -> int:
    blob = json.dumps(
        {
            "code": config.get("code"),
            "start": config.get("start"),
            "end": config.get("end"),
            "type": config.get("type", "ma_cross"),
            "params": config.get("params", {}),
            "fee_rate": config.get("fee_rate"),
            "slippage_rate": config.get("slippage_rate"),
            "cash": config.get("cash"),
        },
        sort_keys=True,
        ensure_ascii=False,
    ).encode()
    return int(hashlib.sha256(blob).hexdigest()[:8], 16)


def settings_data_source(app: Any) -> str | None:
    return (app._jd(app.SETTINGS_P, {}) or {}).get("data_source")


def resolve_data_source(app: Any, config: dict[str, Any]) -> tuple[Any, str]:
    """Resolve the configured market-data fetch function and source name."""
    # 默认本地 StockDB；腾讯常空，通达信仅作备用
    data_source = config.get("data_source") or settings_data_source(app) or "stockdb"
    # Aliases
    if data_source == "tdx_local":
        data_source = "tdx"
    if data_source == "stockdb_local":
        data_source = "stockdb"
    if data_source not in ALLOWED_DATA_SOURCES:
        raise ValueError(
            f"不支持的 data_source: {data_source!r}"
            f"（允许 {sorted(ALLOWED_DATA_SOURCES)}）"
        )
    if data_source == "feed":
        from quant.data.provider import fetch_klines as fetch_fn
    elif data_source == "stockdb":
        from quant.data.providers.stockdb_local import StockDBLocalProvider

        provider = StockDBLocalProvider()
        if not provider.is_available():
            raise ValueError(
                "data_source='stockdb' 不可用：请启动 stockdb.exe 并确认 "
                "127.0.0.1:7899（STOCKDB_HOME / D:\\数据库\\stockdb）"
            )

        def fetch_fn(code: str, start: str, end: str, *, _provider: Any = provider) -> Any:
            return _provider.fetch(code, start, end, period="1d").bars
    elif data_source == "tdx":
        from quant.data.providers.tdx_local import TdxLocalProvider

        provider = TdxLocalProvider()
        if not provider.is_available():
            raise ValueError(
                "data_source='tdx' 不可用：请确认 vipdoc 目录存在"
                "（TDX_VIPDOC / TDX_PATH 或默认 D:\\tdx\\vipdoc；"
                "可选安装 tdxlocal，缺失时回退 struct 解析 .day）"
            )

        def fetch_fn(code: str, start: str, end: str, *, _provider: Any = provider) -> Any:
            return _provider.fetch(code, start, end, period="1d").bars
    else:
        from quant.data.provider import TencentProvider

        provider = TencentProvider()
        provider.daily_bars_fn = app._core.tencent_klines

        def fetch_fn(code: str, start: str, end: str, *, _provider: Any = provider) -> Any:
            return _provider.fetch(code, start, end, period="1d").bars

    app.log_event(
        level="info",
        module="backtest_service",
        event="data_source_used",
        source=data_source,
    )
    return fetch_fn, data_source


def bars_to_panel(bars_map: dict[str, list[dict[str, Any]]]) -> Any:
    """Convert aligned bars to the wide-table shape required by alpha zoo."""
    import pandas as pd

    symbols = list(bars_map)
    if not symbols:
        raise ConfigurationError("bars_map 为空，无法生成 alpha 面板")
    ref = bars_map[symbols[0]]
    dates = pd.to_datetime([b["date"] for b in ref])
    columns = ["open", "close", "high", "low", "volume"]
    panel = {}
    for column in columns:
        panel[column] = pd.DataFrame(
            {symbol: [b.get(column) for b in bars_map[symbol]] for symbol in symbols},
            index=dates,
        )
    return panel


_jd = json_load
_js = json_save
_bars_sha256 = bars_sha256
_bars_to_panel = bars_to_panel
_derive_seed = derive_seed
_normalize_config = normalize_config
_parameter_hash = parameter_hash
