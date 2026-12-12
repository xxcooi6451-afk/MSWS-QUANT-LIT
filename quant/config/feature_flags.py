"""Central feature flags (plan 5.4).

Resolution order (first match wins):

1. explicit ``override`` argument;
2. ``VIBE_FLAG_<NAME>`` environment variable (e.g.
   ``VIBE_FLAG_DECISION_RISK_VETO=0``);
3. JSON config file at ``VIBE_FLAGS_FILE`` (default
   ``config/feature_flags.json``, see ``feature_flags.example.json``);
4. the code default registered in :data:`FLAG_REGISTRY`.

``rollout_percent`` implements a灰度 rollout: with a ``subject`` (symbol, user,
account id...) the flag is enabled for a deterministic share of subjects,
bucketed by ``sha256("<flag>:<subject>")``. No subject means "not in rollout"
unless the percentage is 100.
"""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

_ENV_PREFIX = "VIBE_FLAG_"
_TRUTHY = {"1", "true", "yes", "on", "enabled"}
_FALSY = {"0", "false", "no", "off", "disabled"}
DEFAULT_FLAGS_FILE = "config/feature_flags.json"


@dataclass(frozen=True)
class FlagSpec:
    """Definition of one feature flag."""

    name: str
    default: bool
    description: str
    rollout_percent: int = 0
    owner: str = ""
    since: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "default": self.default,
            "description": self.description,
            "rollout_percent": self.rollout_percent,
            "owner": self.owner,
            "since": self.since,
            "env_var": env_var_for(self.name),
        }


FLAG_REGISTRY: dict[str, FlagSpec] = {
    "decision.risk_veto": FlagSpec(
        name="decision.risk_veto",
        default=True,
        description="风控角色给出强负面信号时否决多头共识（决策融合）",
        owner="quant/selection",
        since="2026-11",
    ),
    "mining.auto_propose_seeds": FlagSpec(
        name="mining.auto_propose_seeds",
        default=True,
        description="高阶挖掘流水线在传入 proposer/提案配置时自动生成 GP 种子",
        owner="quant/services/advanced_mining",
        since="2026-11",
    ),
    "research.global_ledger": FlagSpec(
        name="research.global_ledger",
        default=False,
        description="将全量试验及逐 Run 判定写入跨 Run 只追加研究账本",
        owner="quant/research",
        since="2026-11",
    ),
    "research.sequential_validation": FlagSpec(
        name="research.sequential_validation",
        default=False,
        description=(
            "最终保留集前执行跨 Run 预声明 "
            "alpha-spending 序贯门禁"
        ),
        owner="quant/research",
        since="2026-11",
    ),
    "research.structured_hypothesis": FlagSpec(
        name="research.structured_hypothesis",
        default=False,
        description="要求正式求值候选携带经证据与定义域核验的结构化假设",
        owner="quant/research",
        since="2026-11",
    ),
    "dashboard.realtime_order_stream": FlagSpec(
        name="dashboard.realtime_order_stream",
        default=True,
        description="订单事件推送到实时网关（关闭后仅写库，不发 WS 事件）",
        owner="dashboard/backend",
        since="2026-11",
    ),
    "data.enforce_contract": FlagSpec(
        name="data.enforce_contract",
        default=False,
        description="缓存写入前按 bars.ohlcv 契约校验，违规行拒绝入库并计入数据质量指标",
        owner="quant/data",
        since="2026-11",
    ),
}


def env_var_for(name: str) -> str:
    """Environment variable that overrides ``name``."""
    return _ENV_PREFIX + name.upper().replace(".", "_").replace("-", "_")


def parse_bool(value: Any) -> bool:
    """Parse a boolean-ish value, raising ``ValueError`` when ambiguous."""
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and value in (0, 1):
        return bool(value)
    text = str(value).strip().lower()
    if text in _TRUTHY:
        return True
    if text in _FALSY:
        return False
    raise ValueError(f"cannot interpret {value!r} as a boolean flag value")


def _flags_file_path(config_path: str | Path | None = None) -> Path:
    if config_path is not None:
        return Path(config_path)
    env = os.environ.get("VIBE_FLAGS_FILE")
    if env:
        return Path(env)
    return Path(DEFAULT_FLAGS_FILE)


@lru_cache(maxsize=8)
def _load_file_flags(path_str: str, mtime_ns: int) -> dict[str, bool]:
    """Cached reader; ``mtime_ns`` is part of the cache key for hot reload."""
    try:
        payload = json.loads(Path(path_str).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    if not isinstance(payload, dict):
        return {}
    flags = payload.get("flags", payload)
    if not isinstance(flags, dict):
        return {}
    parsed: dict[str, bool] = {}
    for key, value in flags.items():
        try:
            parsed[str(key)] = parse_bool(value)
        except ValueError:
            continue
    return parsed


def file_flags(config_path: str | Path | None = None) -> dict[str, bool]:
    """Return the flags declared in the JSON config file (may be empty)."""
    path = _flags_file_path(config_path)
    try:
        stat = path.stat()
    except OSError:
        return {}
    return _load_file_flags(str(path), stat.st_mtime_ns)


def reload_flags() -> None:
    """Drop the config-file cache (call after editing the file)."""
    _load_file_flags.cache_clear()


def _bucket(name: str, subject: str) -> int:
    digest = hashlib.sha256(f"{name}:{subject}".encode()).hexdigest()
    return int(digest[:8], 16) % 100


def is_enabled_in_rollout(name: str, subject: str | None, spec: FlagSpec) -> bool:
    """Deterministic 灰度 decision for one subject."""
    if spec.rollout_percent <= 0:
        return False
    if spec.rollout_percent >= 100:
        return True
    if subject is None:
        return False
    return _bucket(name, str(subject)) < spec.rollout_percent


def get_spec(name: str) -> FlagSpec:
    """Return the registered spec, raising ``KeyError`` when unknown."""
    try:
        return FLAG_REGISTRY[name]
    except KeyError as exc:
        known = ", ".join(sorted(FLAG_REGISTRY))
        raise KeyError(f"unknown feature flag {name!r}; known flags: {known}") from exc


def flag(
    name: str,
    *,
    subject: str | None = None,
    override: bool | None = None,
    config_path: str | Path | None = None,
) -> bool:
    """Resolve one flag value.

    ``subject`` only matters for flags with a non-zero ``rollout_percent``;
    when a rollout is configured the returned value is
    ``env/file/default AND in_rollout``.
    """
    spec = get_spec(name)

    raw: bool | None = override
    if raw is None:
        env_value = os.environ.get(env_var_for(name))
        if env_value is not None:
            raw = parse_bool(env_value)
    if raw is None:
        file_value = file_flags(config_path).get(name)
        if file_value is not None:
            raw = file_value
    if raw is None:
        raw = spec.default

    if spec.rollout_percent > 0:
        return bool(raw) and is_enabled_in_rollout(name, subject, spec)
    return bool(raw)


def describe_flags() -> list[dict[str, Any]]:
    """Return every registered flag with defaults and current overrides."""
    described: list[dict[str, Any]] = []
    for name, spec in sorted(FLAG_REGISTRY.items()):
        env_value = os.environ.get(env_var_for(name))
        entry = spec.to_dict()
        entry["env_set"] = env_value is not None
        entry["effective"] = flag(name)
        described.append(entry)
    return described


__all__ = [
    "FlagSpec",
    "FLAG_REGISTRY",
    "DEFAULT_FLAGS_FILE",
    "env_var_for",
    "parse_bool",
    "file_flags",
    "reload_flags",
    "is_enabled_in_rollout",
    "get_spec",
    "flag",
    "describe_flags",
]
