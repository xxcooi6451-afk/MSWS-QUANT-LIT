"""Production source parseability contracts."""
from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PRODUCTION_ROOTS = ("quant", "deploy", "home", "tools", "scripts")


def test_all_production_python_files_parse() -> None:
    errors: list[str] = []

    for root_name in PRODUCTION_ROOTS:
        root = ROOT / root_name
        if not root.exists():
            continue
        for path in sorted(root.rglob("*.py")):
            if "__pycache__" in path.parts:
                continue
            try:
                ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            except SyntaxError as exc:
                errors.append(f"{path.relative_to(ROOT)}: {exc}")

    assert not errors, "production Python files must remain parseable:\n" + "\n".join(errors)
