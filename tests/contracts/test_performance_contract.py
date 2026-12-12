"""IFC-R3 §3.9 铁律5：指标不可重复定义。

Sharpe 等绩效指标只允许存在唯一实现（当前为 legacy deploy/core.py # metrics，
P1 迁移至 PerformanceEngine）；静态扫描禁止其他模块自行计算。
"""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

# Sharpe 的真正"实现"特征：函数/方法定义 (`def compute_sharpe / def _sharpe`)
# 或 sharpe 命名变量 = mean/std 算式
# 简单提及（docstring / 属性名 `oos_sharpe`）不算违规
SHARPE_IMPL = re.compile(
    r"(?:def\s+(?:_?(?:compute|calculate|annualized)_?)?_?sharpe(?:_ratio)?\s*\(|"
    r"\w*[Ss]harpe\w*\s*=\s*(?:mean|std|np\.mean|np\.std|statistics\.)|"
    r"sharpe\s*=\s*\(?\s*(?:mean|np\.mean)\s*[/÷])",
    re.IGNORECASE,
)

SCAN_DIRS = ["deploy", "quant"]
# 白名单：legacy 引擎（唯一现役实现）+ 唯一 PerformanceEngine
ALLOWED_FILES = {
    "deploy/core.py",                # legacy 唯一现役实现（deprecated）
    "quant/backtest/performance.py", # PerformanceEngine：统一绩效计算
    "quant/backtest/walk_forward.py", # W3.2 walk-forward 入口
    "quant/backtest/walk_forward_metrics.py", # W3.2 DSR 指标实现
}


def _py_files():
    for d in SCAN_DIRS:
        base = ROOT / d
        if base.exists():
            yield from base.rglob("*.py")


def test_sharpe_detector_ignores_metric_collection_helpers():
    collection_helper = "def _is_oos_sharpes(result): ..."
    implementation = "def calculate_sharpe(returns): ..."
    direct_formula = "sharpe = np.mean(returns) / np.std(returns)"

    assert not SHARPE_IMPL.search(collection_helper)
    assert SHARPE_IMPL.search(implementation)
    assert SHARPE_IMPL.search(direct_formula)


def test_sharpe_single_implementation():
    offenders = []
    for path in _py_files():
        rel = path.relative_to(ROOT).as_posix()
        if rel in ALLOWED_FILES:
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        for i, line in enumerate(text.splitlines(), 1):
            if SHARPE_IMPL.search(line) and not line.strip().startswith("#"):
                offenders.append(f"{rel}:{i}")
    assert not offenders, \
        f"检测到 Sharpe 重复实现（铁律5，只有 PerformanceEngine 有权计算）: {offenders}"
