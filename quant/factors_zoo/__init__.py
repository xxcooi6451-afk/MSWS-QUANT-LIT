"""vendored 官方 alpha 库（Qlib158 / Alpha101 / GTJA191 / Academic）。

来源：vibe-trading-ai 包内 `src/factors`（site-packages）。本目录为其自包含副本：
`zoo/<zoo>/*.py` 与 `base.py` 为逐字节拷贝（仅将引用改写为 `quant.factors_zoo.base`），
离线可用，与已安装的 `src` 包完全解耦。升级源时覆盖 `zoo/` + `base.py` 并对
`from src.factors.base import` 统一替换即可同步。
"""

from __future__ import annotations

import importlib
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from .parametric import (
    FactorSpec,
    ParametricFactor,
    build_factor,
    parametric_factor,
)
from .zoo.qlib158.generated import FACTORS as QLIB158_FACTORS

_ROOT = Path(__file__).resolve().parent
_ZOOS: list[str] = ["academic", "alpha101", "gtja191", "qlib158"]
_ZOO_DIR = _ROOT / "zoo"


def iter_alphas() -> Iterator[dict[str, Any]]:
    """逐个读取四个 zoo 的因子模块，产出 {zoo, id, meta, compute, module}。

    按文件名排序惰性导入，不预先加载全量，避免重负载。
    """
    for zoo in _ZOOS:
        d = _ZOO_DIR / zoo
        if not d.is_dir():
            continue
        for f in sorted(d.glob("*.py")):
            if f.name.startswith("_"):
                continue
            mod = importlib.import_module(f"quant.factors_zoo.zoo.{zoo}.{f.stem}")
            compute = getattr(mod, "compute", None)
            if compute is None:
                continue
            meta = getattr(mod, "__alpha_meta__", None) or {}
            alpha_id = meta.get("id") or getattr(mod, "ALPHA_ID", None) or f"{zoo}.{f.stem}"
            yield {
                "zoo": zoo,
                "id": alpha_id,
                "file": f.stem,
                "meta": meta,
                "compute": compute,
                "module": mod,
            }


def list_alphas() -> list[dict[str, Any]]:
    """返回所有因子的轻量索引（id/zoo/theme/formula 摘要），不含 compute。"""
    return [{
        "id": a["id"],
        "zoo": a["zoo"],
        "file": a["file"],
        "theme": a["meta"].get("theme", []),
        "formula_latex": a["meta"].get("formula_latex"),
    } for a in iter_alphas()]


def count_alphas() -> int:
    """可用 `compute` 的因子总数。"""
    return sum(1 for _ in iter_alphas())


def find_alpha(alpha_id: str) -> dict[str, Any] | None:
    """按 id（含 `zoo.prefix` 或裸 id）定位单因子；未命中返回 None。"""
    for a in iter_alphas():
        if a["id"] == alpha_id or a["id"].endswith("." + alpha_id) \
                or a["id"].split(".")[-1] == alpha_id:
            return a
    return None


def compute_alpha(alpha_id: str, panel: dict) -> Any:
    """定位并计算单个因子，entity 缺失时抛 KeyError。

    panel 为 {列名: 宽表 DataFrame}（index=date, columns=symbols）。
    """
    entry = find_alpha(alpha_id)
    if entry is None:
        raise KeyError(f"alpha not found: {alpha_id!r}")
    return entry["compute"](panel)


__all__ = [
    "FactorSpec",
    "ParametricFactor",
    "build_factor",
    "parametric_factor",
    "QLIB158_FACTORS",
    "compute_alpha",
    "count_alphas",
    "find_alpha",
    "iter_alphas",
    "list_alphas",
]
