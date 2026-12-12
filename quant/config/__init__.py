"""Unified configuration management.

``pydantic-settings`` is preferred when installed; this module falls back to a
plain environment-reading container so ``import quant.config`` never fails in
environments without the optional dependency (pydantic v2 removed the bundled
``BaseSettings``).
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

_DEFAULTS: dict[str, Any] = {
    # App
    "APP_NAME": "vibe-trading",
    "APP_ENV": "development",
    "DEBUG": True,
    # Data
    "DATA_ROOT": "./data",
    "CACHE_DIR": "./cache",
    "LOG_DIR": "./logs",
    # Database
    "REDIS_HOST": "localhost",
    "REDIS_PORT": 6379,
    "REDIS_DB": 0,
    "REDIS_PASSWORD": None,
    "ROCKSDB_PATH": "./rocksdb",
    # API
    "TUSHARE_TOKEN": None,
    "AKSHARE_ENABLED": True,
    # Model
    "MODEL_DIR": "./models",
    "MLFLOW_TRACKING_URI": "file:./mlruns",
    # Backtest
    "BACKTEST_INITIAL_CAPITAL": 1_000_000.0,
    "BACKTEST_COMMISSION": 0.0003,
    "BACKTEST_SLIPPAGE": 0.0001,
    # Factor mining
    "FACTOR_MINING_POPULATION_SIZE": 100,
    "FACTOR_MINING_GENERATIONS": 20,
    "FACTOR_MINING_MAX_DEPTH": 4,
    "FACTOR_MINING_MAX_NODES": 15,
}

_TRUTHY = {"1", "true", "yes", "on"}
_FALSY = {"0", "false", "no", "off"}


def _coerce_env(raw: str, default: Any) -> Any:
    """Coerce an environment string to the type of the declared default."""
    text = raw.strip()
    if isinstance(default, bool):
        lowered = text.lower()
        if lowered in _TRUTHY:
            return True
        if lowered in _FALSY:
            return False
        raise ValueError(f"invalid boolean value {raw!r}")
    if isinstance(default, int):
        return int(text)
    if isinstance(default, float):
        return float(text)
    return text


try:  # preferred: pydantic-settings
    from pydantic_settings import BaseSettings

    class Settings(BaseSettings):
        """Pydantic-backed settings (env + .env file)."""

        APP_NAME: str = _DEFAULTS["APP_NAME"]
        APP_ENV: str = _DEFAULTS["APP_ENV"]
        DEBUG: bool = _DEFAULTS["DEBUG"]
        DATA_ROOT: str = _DEFAULTS["DATA_ROOT"]
        CACHE_DIR: str = _DEFAULTS["CACHE_DIR"]
        LOG_DIR: str = _DEFAULTS["LOG_DIR"]
        REDIS_HOST: str = _DEFAULTS["REDIS_HOST"]
        REDIS_PORT: int = _DEFAULTS["REDIS_PORT"]
        REDIS_DB: int = _DEFAULTS["REDIS_DB"]
        REDIS_PASSWORD: str | None = _DEFAULTS["REDIS_PASSWORD"]
        ROCKSDB_PATH: str = _DEFAULTS["ROCKSDB_PATH"]
        TUSHARE_TOKEN: str | None = _DEFAULTS["TUSHARE_TOKEN"]
        AKSHARE_ENABLED: bool = _DEFAULTS["AKSHARE_ENABLED"]
        MODEL_DIR: str = _DEFAULTS["MODEL_DIR"]
        MLFLOW_TRACKING_URI: str = _DEFAULTS["MLFLOW_TRACKING_URI"]
        BACKTEST_INITIAL_CAPITAL: float = _DEFAULTS["BACKTEST_INITIAL_CAPITAL"]
        BACKTEST_COMMISSION: float = _DEFAULTS["BACKTEST_COMMISSION"]
        BACKTEST_SLIPPAGE: float = _DEFAULTS["BACKTEST_SLIPPAGE"]
        FACTOR_MINING_POPULATION_SIZE: int = _DEFAULTS["FACTOR_MINING_POPULATION_SIZE"]
        FACTOR_MINING_GENERATIONS: int = _DEFAULTS["FACTOR_MINING_GENERATIONS"]
        FACTOR_MINING_MAX_DEPTH: int = _DEFAULTS["FACTOR_MINING_MAX_DEPTH"]
        FACTOR_MINING_MAX_NODES: int = _DEFAULTS["FACTOR_MINING_MAX_NODES"]

        model_config = {
            "env_file": ".env",
            "env_file_encoding": "utf-8",
            "case_sensitive": True,
            "extra": "ignore",
        }

except ImportError:  # pragma: no cover - exercised only without the dependency

    class Settings:  # type: ignore[no-redef]
        """Environment-backed settings used when pydantic-settings is absent."""

        def __init__(self) -> None:
            for key, default in _DEFAULTS.items():
                raw = os.environ.get(key)
                setattr(self, key, _coerce_env(raw, default) if raw is not None else default)

        def __repr__(self) -> str:  # pragma: no cover - debug helper
            return f"Settings(APP_ENV={self.APP_ENV!r})"


# Global configuration instance
settings = Settings()


def get_data_path(*parts: str) -> Path:
    """Get a path under the configured data root."""
    return Path(settings.DATA_ROOT).joinpath(*parts)


def get_cache_path(*parts: str) -> Path:
    """Get a path under the configured cache root."""
    return Path(settings.CACHE_DIR).joinpath(*parts)


def get_model_path(*parts: str) -> Path:
    """Get a path under the configured model root."""
    return Path(settings.MODEL_DIR).joinpath(*parts)


def get_log_path(*parts: str) -> Path:
    """Get a path under the configured log root."""
    return Path(settings.LOG_DIR).joinpath(*parts)


def ensure_dirs() -> None:
    """Create the directories the settings point at."""
    for path in (settings.DATA_ROOT, settings.CACHE_DIR, settings.LOG_DIR, settings.MODEL_DIR):
        Path(path).mkdir(parents=True, exist_ok=True)


__all__ = [
    "Settings",
    "settings",
    "get_data_path",
    "get_cache_path",
    "get_model_path",
    "get_log_path",
    "ensure_dirs",
]
