"""守卫：源码里不得出现"被转义吞行"与 U+FFFD 替换字符。

这两类缺陷在本仓库反复出现（见 ``docs/audit/MOJIBAKE_REPAIR_2026.md``）：

* **换行被写成字面的反斜杠-n**：后续语句会被并进上一行注释里整段失效。
  ``heuristic_seeding.ExpressionTree.evaluate`` 曾因此让常量叶子返回
  ``np.array([0.0])``，而常量占种子叶子约 61%，搜索主路径被静默污染。
* **U+FFFD 替换字符**：解码失败的痕迹，通常伴随整行逻辑被吞掉。

检测必须走 tokenizer：朴素地按 ``#`` 切字符串会把字符串字面量里的 ``#``
误判成注释（第一版扫描器就踩过这个坑）。
"""

from __future__ import annotations

import ast
import io
import tokenize
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCAN_ROOTS = ("quant", "scripts", "tests", "deploy", "home")
SKIP_PARTS = {
    ".venv",
    "__pycache__",
    "node_modules",
    ".git",
    "site-packages",
    "TradingAgents-CN-main",
}
BACKSLASH = "\\"
ESCAPES = (BACKSLASH + "n", BACKSLASH + "t", BACKSLASH + "r")
REPLACEMENT = "\ufffd"


def _escaped_comment_lines(text: str) -> list[tuple[int, str]]:
    """Comments whose token text contains a literal escape sequence."""
    found: list[tuple[int, str]] = []
    for token in tokenize.generate_tokens(io.StringIO(text).readline):
        if token.type != tokenize.COMMENT:
            continue
        if any(escape in token.string for escape in ESCAPES):
            found.append((token.start[0], token.string))
    return found


def test_detector_flags_escaped_newline_in_comment():
    sample = "def f():\n    return 1\n    # a" + ESCAPES[0] + " b" + ESCAPES[0]
    assert [line for line, _ in _escaped_comment_lines(sample)] == [3]


def test_detector_ignores_string_literals_and_real_newlines():
    sample = (
        'def f():\n    """doc\n    more\n    """\n'
        '    return "# not a comment' + ESCAPES[0] + '"\n'
    )
    assert _escaped_comment_lines(sample) == []


def test_scan_roots_have_no_mangled_lines():
    offenders: dict[str, list[str]] = {}
    for name in SCAN_ROOTS:
        scan_root = ROOT / name
        if not scan_root.exists():
            continue
        for path in sorted(scan_root.rglob("*.py")):
            if any(part in SKIP_PARTS for part in path.parts):
                continue
            relative = str(path.relative_to(ROOT))
            text = path.read_text(encoding="utf-8")
            if REPLACEMENT in text:
                offenders.setdefault(relative, []).append("U+FFFD")
            try:
                for line, snippet in _escaped_comment_lines(text):
                    offenders.setdefault(relative, []).append(
                        f"line {line}: {snippet[:60]}"
                    )
            except tokenize.TokenError as exc:
                offenders.setdefault(relative, []).append(f"tokenize failed: {exc}")
    assert not offenders, f"mangled source found: {offenders}"


def _first_party_files():
    for name in SCAN_ROOTS:
        scan_root = ROOT / name
        if not scan_root.exists():
            continue
        for path in sorted(scan_root.rglob("*.py")):
            if any(part in SKIP_PARTS for part in path.parts):
                continue
            yield path


def test_first_party_files_parse():
    """每个第一方 Python 文件都必须能解析。

    tokenize 不校验缩进结构，所以"``try:`` 后面少缩进一层"这类错误它会放过
    （2026-11-16 真出现过：并发改写把 ``_save_disk_index`` 的 ``with`` 打到与
    ``try`` 同级，整个包直接 ImportError）。这里补一层 ``ast.parse``。
    """
    offenders: dict[str, str] = {}
    for path in _first_party_files():
        try:
            # 用 utf-8-sig 读：CPython 导入时会吃掉 UTF-8 BOM，用 utf-8 读
            # 会把 BOM 当成 U+FEFF 报"invalid non-printable character"，
            # 那是假阳性（仓库里确实有带 BOM 的历史文件）。
            ast.parse(path.read_text(encoding="utf-8-sig"))
        except SyntaxError as exc:
            offenders[str(path.relative_to(ROOT))] = f"line {exc.lineno}: {exc.msg}"
        except (UnicodeDecodeError, OSError) as exc:
            offenders[str(path.relative_to(ROOT))] = f"读取失败: {exc}"
    assert not offenders, f"存在无法解析的源文件：{offenders}"
