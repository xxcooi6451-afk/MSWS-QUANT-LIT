"""Supply-chain/quality guard: no byte-identical duplicate modules.

Round 11 found ``quant/factors/mining/gp_v2/dsl/evaluator.py`` to be a
byte-for-byte copy of ``parser.py`` (988 lines, imported by nothing). The
existing ``test_no_dead_code.py`` only checked one historic case, so this
adds a general guard.

Files below ``MIN_BYTES`` are skipped so trivial stubs (short ``__init__``
modules, single-line re-exports) do not trip the check.
"""
from __future__ import annotations

import ast
import hashlib
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
QUANT = ROOT / "quant"
MIN_BYTES = 1500


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _duplicate_groups() -> dict[str, list[str]]:
    groups: dict[str, list[str]] = defaultdict(list)
    for path in sorted(QUANT.rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        if path.stat().st_size < MIN_BYTES:
            continue
        groups[_digest(path)].append(str(path.relative_to(ROOT)).replace("\\", "/"))
    return {h: v for h, v in groups.items() if len(v) > 1}


def test_no_byte_identical_duplicate_modules():
    dups = _duplicate_groups()
    assert not dups, (
        "byte-identical duplicate modules found (delete the copy):\n"
        + "\n".join("  " + " == ".join(paths) for paths in dups.values())
    )


def test_scan_actually_sees_candidates():
    """Guard against the scan silently matching nothing (e.g. wrong root)."""
    count = sum(
        1
        for p in QUANT.rglob("*.py")
        if "__pycache__" not in p.parts and p.stat().st_size >= MIN_BYTES
    )
    assert count > 50, f"only {count} candidate modules scanned; check ROOT/MinBytes"


# Round 13 收敛记录：以下路径已确证为零外部引用的重复实现并删除，禁止复活。
#
# ``gp_v2/dsl`` 是 ``quant/factors/mining/dsl`` 的子集副本：AST 导入图
# （1356 个文件）显示它没有任何外部入边，其 79 个顶层符号 100% 被活跃版
# 包含，且全仓 5 处 ``parse_expression`` 中它是冗余的一份。
#
# ``gp_v2/core/nsga2.py`` 是第三套 NSGA2：只被同包 ``__init__`` 引用，而该
# 包零外部引用；主实现是 ``gp_v2/search/gp_v2_search.py``（测试也用它）。
CONVERGED_DUPLICATE_PATHS = (
    "quant/factors/mining/gp_v2/dsl",
    "quant/factors/mining/gp_v2/core/nsga2.py",
)


def test_converged_duplicate_paths_are_not_reintroduced():
    for rel in CONVERGED_DUPLICATE_PATHS:
        assert not (ROOT / rel).exists(), (
            f"{rel} 已判定为重复实现并删除，不应重新引入。"
            "如确需恢复，请一并更新本守卫与 "
            "docs/audit/GP_DUPLICATION_AUDIT_2026.md。"
        )


# ── 同名定义守卫 ────────────────────────────────────────────────────────────
GP_V2 = QUANT / "factors" / "mining" / "gp_v2"

# gp_v2 内已知的**跨模块同名类**基线（"不得扩散"清单）。
#
# 2026-11-12 收敛记录：`evaluation/` 与 `statistics/` 曾各持一套同名类族
# （CompositeFitness* / FactorGrade*，共 7 个名字），两者 AST 仅差文档字符串，
# 权重口径为 0.15/0.15 vs 0.10/0.20。因两份模块文档都写 0.10/0.20，已统一到
# evaluation 实现，statistics 侧改为薄重导出——那 7 个名字因此从本基线移除。
# 详见 docs/audit/GP_DUPLICATION_AUDIT_2026.md §9.1。
#
# 剩余 3 个是**不同包各自合理的同名类**（分布式缓存 / 正交化与组合层的风险模型、
# 加权方案枚举），非重复实现，保留在基线中以便任何新增同名类都被拦下。
KNOWN_CROSS_MODULE_DUPLICATES: dict[str, tuple[str, ...]] = {
    "RiskModelConfig": (
        "quant/factors/mining/gp_v2/orthogonalization/risk_model.py",
        "quant/factors/mining/gp_v2/portfolio/risk_model.py",
    ),
    "WeightingScheme": (
        "quant/factors/mining/gp_v2/orthogonalization/weighting.py",
        "quant/factors/mining/gp_v2/portfolio/construction.py",
    ),
}


def _toplevel_names(path: Path) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    return [
        node.name
        for node in tree.body
        if isinstance(node, (ast.ClassDef, ast.FunctionDef))
    ]


def test_no_duplicate_toplevel_definitions_within_a_module():
    """同一模块内重复定义同名类/函数会让先出现的定义被静默覆盖，必须为 0。"""
    offenders: list[str] = []
    scanned = 0
    for path in sorted(QUANT.rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        scanned += 1
        names = _toplevel_names(path)
        counts: dict[str, int] = defaultdict(int)
        for name in names:
            counts[name] += 1
        repeated = sorted(n for n, c in counts.items() if c > 1)
        if repeated:
            offenders.append(
                f"{path.relative_to(ROOT).as_posix()}: {repeated}")
    assert scanned > 200, f"仅扫描到 {scanned} 个模块，检查 ROOT/QUANT"
    assert not offenders, (
        "同一模块内出现重复顶层定义（先定义会被静默覆盖）：\n"
        + "\n".join("  " + o for o in offenders)
    )


def test_cross_module_class_name_duplicates_do_not_spread():
    """gp_v2 内跨模块同名类必须与已记录基线完全一致（收敛也要同步收紧）。"""
    by_name: dict[str, set[str]] = defaultdict(set)
    for path in sorted(GP_V2.rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        rel = path.relative_to(ROOT).as_posix()
        for node in tree.body:
            if isinstance(node, ast.ClassDef):
                by_name[node.name].add(rel)
    current = {
        name: tuple(sorted(paths))
        for name, paths in by_name.items()
        if len(paths) > 1
    }
    assert current == KNOWN_CROSS_MODULE_DUPLICATES, (
        "gp_v2 跨模块同名类与基线不一致。\n"
        f"新增: {sorted(set(current) - set(KNOWN_CROSS_MODULE_DUPLICATES))}\n"
        f"消失: {sorted(set(KNOWN_CROSS_MODULE_DUPLICATES) - set(current))}\n"
        "新增同名类请先消除分叉；若已收敛，请同步收紧 "
        "KNOWN_CROSS_MODULE_DUPLICATES 并更新 "
        "docs/audit/GP_DUPLICATION_AUDIT_2026.md。"
    )
