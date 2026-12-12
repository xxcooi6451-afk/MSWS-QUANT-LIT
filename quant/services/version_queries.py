"""S3 后续：diff/谱系只读查询服务层。

消费 quant/backtest/run_diff.py 与 quant/store/version_index.py，
供 deploy/app_server.py HTTP 路由调用。不持有状态；谱系按需在内存
duckdb（:memory:）重建 VersionIndex（仓库无进程外 duckdb 实例）。
"""
from __future__ import annotations

import json
import re
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from quant.exceptions import ConfigurationError, DataError

if TYPE_CHECKING:
    from quant.store.version_index import VersionIndex

_RID = re.compile(r'[0-9A-Za-z_-]+')


class RunNotFound(FileNotFoundError):
    pass


def _load_run(runs_dir: str, run_id: str) -> dict[str, Any]:
    if not _RID.fullmatch(run_id or ""):
        raise RunNotFound(run_id)
    fp = Path(runs_dir) / (run_id + ".json")
    if not fp.is_file():
        raise RunNotFound(run_id)
    try:
        result = json.loads(fp.read_text(encoding="utf-8"))
        if isinstance(result, dict):
            return result
        raise DataError(f"run 数据格式错误（非字典）: {run_id}")
    except json.JSONDecodeError as e:
        raise DataError(f"run 数据损坏（JSON 非法）: {run_id}: {e}") from e


def _normalize_nav(rec: dict[str, Any]) -> None:
    nav = rec.get("nav")
    if nav and isinstance(nav[0], dict):
        out = []
        for pt in nav:
            if not isinstance(pt, dict) or not isinstance(
                    pt.get("value"), (int, float)):
                raise DataError(f"nav 序列含缺失/非数值 value 点: {pt!r}")
            out.append(float(pt["value"]))
        rec["nav"] = out


def _normalize_created(value: Any) -> str:
    """created 归一为可比较字符串：epoch → UTC ISO；str 原样；其余 str()。"""
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, (int, float)):
        return datetime.fromtimestamp(value, tz=UTC).strftime(
            "%Y-%m-%dT%H:%M:%SZ")
    return str(value or "")


def diff_runs_by_id(runs_dir: str, a: str, b: str) -> dict[str, Any]:
    from quant.backtest.hashes import _CONFIG_KEYS as _CONFIG_SRC
    from quant.backtest.hashes import config_hash, parameter_hash
    from quant.backtest.run_diff import diff_runs
    ra, rb = _load_run(runs_dir, a), _load_run(runs_dir, b)
    _normalize_nav(ra)
    _normalize_nav(rb)
    report = diff_runs(ra, rb)
    out = asdict(report)
    out["metric_diffs"] = [dict(m) for m in report.metric_diffs]
    # T3 根因层：参数/配置/数据三层 hash 定位涨跌来源
    ch = [config_hash({k: r.get(k) for k in _CONFIG_SRC if k in r})
          for r in (ra, rb)]
    ph = [parameter_hash(r.get("params") or {}) for r in (ra, rb)]
    sha = [r.get("dataset_sha256") for r in (ra, rb)]
    out["root_cause"] = {
        "config_hash_a": ch[0], "config_hash_b": ch[1],
        "config_equal": ch[0] == ch[1],
        "parameter_hash_a": ph[0], "parameter_hash_b": ph[1],
        "params_equal": ph[0] == ph[1],
        "data_equal": (sha[0] == sha[1]) if all(sha) else None,
    }
    return out


def _load_all_runs(runs_dir: str) -> list[dict[str, Any]]:
    recs: list[dict[str, Any]] = []
    for fp in Path(runs_dir).glob("*.json"):
        try:
            rec = json.loads(fp.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            continue
        if rec.get("id"):
            recs.append(rec)
    return recs


def _build_index(runs_dir: str) -> VersionIndex:
    from quant.store.version_index import VersionIndex
    idx = VersionIndex(":memory:")
    recs = _load_all_runs(runs_dir)
    for r in recs:
        r["created"] = _normalize_created(r.get("created"))
    recs.sort(key=lambda r: r["created"])
    for r in recs:
        idx.register(r)
    return idx


def lineage_chain(runs_dir: str, run_id: str) -> list[str]:
    if not _RID.fullmatch(run_id or ""):
        raise ConfigurationError("非法 run_id")
    idx = _build_index(runs_dir)
    try:
        return cast("list[str]", idx.lineage(run_id))
    finally:
        idx.close()


def list_strategy_versions(runs_dir: str, strategy_type: str) -> list[dict[str, Any]]:
    if not strategy_type or len(strategy_type) > 64:
        raise ConfigurationError("非法 strategy_type")
    idx = _build_index(runs_dir)
    try:
        return cast("list[dict[str, Any]]", idx.list_versions(strategy_type))
    finally:
        idx.close()
