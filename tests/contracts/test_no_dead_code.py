"""R-2: 死代码复制契约护栏（防止 F-2 修复倒退）。

检测策略：
  - tests/contracts/test_data_consistency.py 不应重复定义
    ConsistencyReport / _pearson / analyze_case / _akshare_fetch / _tencent_fetch
    （这些应统一复用 deploy.data_consistency 的版本）
  - 这是一个轻量级文本/语法扫描，避免 AST 依赖过重
"""
from __future__ import annotations

import re
from pathlib import Path

TEST_FILE = Path("tests/contracts/test_data_consistency.py")


def test_no_dead_code_duplication():
    """测试文件不应重复定义生产代码中已有的类/函数。"""
    text = TEST_FILE.read_text(encoding="utf-8")

    # 检测项：(正则, 描述)
    forbidden = [
        (r"^@dataclass\s*\nclass\s+ConsistencyReport", "重复定义 ConsistencyReport"),
        (r"^def\s+_pearson\s*\(", "重复定义 _pearson"),
        (r"^def\s+analyze_case\s*\(", "重复定义 analyze_case"),
        (r"^def\s+_akshare_fetch\s*\(", "重复定义 _akshare_fetch"),
        (r"^def\s+_tencent_fetch\s*\(", "重复定义 _tencent_fetch"),
    ]

    violations = []
    for pat, desc in forbidden:
        for m in re.finditer(pat, text, re.MULTILINE):
            # 检查上下文：若紧跟着有 from deploy.data_consistency import 一行，则允许
            # （不可能，因为 import 在前；此规则为未来留扩展）
            line_no = text[:m.start()].count("\n") + 1
            violations.append(f"  L{line_no}: {desc}")

    assert not violations, (
        f"{TEST_FILE} 不应重复定义以下符号（应统一复用 deploy.data_consistency）：\n"
        + "\n".join(violations)
    )


def test_no_legacy_core_import_in_tests():
    """测试不应从 `from core import` 走 legacy 路径（应走 deploy.core）。"""
    # 测试文件如需 tencent_klines，必须经 deploy.core
    bad_pattern = re.compile(r"^from\s+core\s+import", re.MULTILINE)

    # 只检查 tests/contracts/ 下的 *_fetch 函数
    tests_dir = Path("tests/contracts")
    offenders = []
    for fp in tests_dir.glob("*.py"):
        for m in bad_pattern.finditer(fp.read_text(encoding="utf-8")):
            line_no = m.string[:m.start()].count("\n") + 1
            offenders.append(f"  {fp}:L{line_no}")

    assert not offenders, (
        "tests/contracts/ 不应使用 'from core import'（legacy core.py）；\n"
        "请改用 deploy.core（如 deploy.data_consistency.tencent_fetch）：\n"
        + "\n".join(offenders)
    )


if __name__ == "__main__":
    test_no_dead_code_duplication()
    test_no_legacy_core_import_in_tests()
    print("[R-2] dead code guards passed")
