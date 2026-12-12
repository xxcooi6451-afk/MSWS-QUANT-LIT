"""Guard: every lazily exported name must actually resolve."""
from __future__ import annotations

import ast
import importlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
QUANT = ROOT / "quant"


def _lazy_export_tables(path: Path):
    """Yield (table_name, {exported_name: submodule}) for module-level dict tables."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    if not any(isinstance(node, ast.FunctionDef) and node.name == "__getattr__"
               for node in tree.body):
        return
    for node in tree.body:
        if isinstance(node, ast.Assign):
            value, target = node.value, node.targets[0]
        elif isinstance(node, ast.AnnAssign):
            value, target = node.value, node.target
        else:
            continue
        if not isinstance(value, ast.Dict) or not value.keys:
            continue
        if not all(isinstance(k, ast.Constant) and isinstance(k.value, str)
                   for k in value.keys):
            continue
        if not all(isinstance(v, ast.Constant) and isinstance(v.value, str)
                   for v in value.values):
            continue
        name = getattr(target, "id", None)
        if name:
            yield name, {k.value: v.value
                         for k, v in zip(value.keys, value.values, strict=True)}


def _module_name(path: Path) -> str:
    return ".".join(path.relative_to(ROOT).parent.parts)


def test_detector_finds_a_lazy_export_table(tmp_path):
    sample = tmp_path / "__init__.py"
    sample.write_text(
        "from typing import Any\n"
        "_EXPORTS = {'Thing': 'submodule'}\n"
        "def __getattr__(name: str) -> Any:\n"
        "    return _EXPORTS.get(name)\n",
        encoding="utf-8")
    tables = list(_lazy_export_tables(sample))
    assert tables == [("_EXPORTS", {"Thing": "submodule"})]


def test_every_lazy_export_resolves():
    unresolved: dict[str, str] = {}
    checked = 0
    for path in sorted(QUANT.rglob("__init__.py")):
        if any(
            part.startswith("_")
            for part in path.relative_to(QUANT).parts[:-1]
        ):
            continue
        try:
            tables = list(_lazy_export_tables(path))
        except SyntaxError as exc:
            unresolved[str(path.relative_to(ROOT))] = f"SyntaxError: {exc}"
            continue
        if not tables:
            continue
        module_name = _module_name(path)
        try:
            module = importlib.import_module(module_name)
        except Exception as exc:
            unresolved[module_name] = f"import failed: {exc}"
            continue
        for table_name, mapping in tables:
            for exported in mapping:
                checked += 1
                try:
                    getattr(module, exported)
                except Exception as exc:
                    unresolved[f"{module_name}.{exported}"] = (
                        f"{table_name} -> {mapping[exported]}: {exc}")
    assert not unresolved, f"懒加载导出名无法解析：{unresolved}"
    # 顺序很重要：先把真实原因（语法错误 / 导入失败 / 悬空映射）报出来，
    # 再检查"检测逻辑本身是否还有效"。共享工作区里他人正在重写 __init__.py
    # 时，前者会先失败并给出可读信息，而不是丢一句 checked=0。
    assert checked > 0, "没有扫到任何懒加载导出表，检测逻辑可能失效"
