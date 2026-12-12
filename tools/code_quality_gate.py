"""Repository function-size and complexity gate.

The gate scans production Python roots only. Tests, vendored projects, and
data files are intentionally outside the default scan roots.
"""

from __future__ import annotations

import argparse
import ast
import json
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MAX_FUNCTION_LINES = 80
DEFAULT_MAX_COMPLEXITY = 20
DEFAULT_SCAN_ROOTS = ("quant", "deploy", "home", "tools", "scripts")
DEFAULT_BASELINE = ROOT / "tools" / "code_quality_baseline.json"


@dataclass(frozen=True)
class FunctionFinding:
    """A production function that exceeds one of the quality thresholds."""

    file: str
    qualified_name: str
    start_line: int
    length: int
    complexity: int

    @property
    def key(self) -> str:
        return f"{self.file}::{self.qualified_name}"


@dataclass(frozen=True)
class QualityReport:
    """Result of scanning the repository against its current baseline."""

    findings: tuple[FunctionFinding, ...]
    violations: tuple[str, ...]
    stale: tuple[str, ...]

    @property
    def ok(self) -> bool:
        return not self.violations and not self.stale


def _qualified_functions(node: ast.AST, prefix: str = "") -> Iterable[tuple[ast.AST, str]]:
    """Yield functions with stable class/function-qualified names."""
    for child in ast.iter_child_nodes(node):
        if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
            name = f"{prefix}.{child.name}" if prefix else child.name
            yield child, name
            yield from _qualified_functions(child, name)
        elif isinstance(child, ast.ClassDef):
            name = f"{prefix}.{child.name}" if prefix else child.name
            yield from _qualified_functions(child, name)
        else:
            yield from _qualified_functions(child, prefix)


def _function_complexity(node: ast.AST) -> int:
    """Approximate cyclomatic complexity, excluding nested function bodies."""
    complexity = 1
    pending = list(ast.iter_child_nodes(node))
    while pending:
        child = pending.pop()
        if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        if isinstance(child, (ast.If, ast.For, ast.AsyncFor, ast.While, ast.ExceptHandler, ast.IfExp, ast.Assert)):
            complexity += 1
        elif isinstance(child, ast.BoolOp):
            complexity += max(len(child.values) - 1, 1)
        elif isinstance(child, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            complexity += len(child.generators)
        elif isinstance(child, ast.comprehension) or hasattr(ast, "match_case") and isinstance(child, ast.match_case):
            complexity += 1
        pending.extend(ast.iter_child_nodes(child))
    return complexity


def scan_file(
    path: Path,
    root: Path | None = None,
    max_lines: int = DEFAULT_MAX_FUNCTION_LINES,
    max_complexity: int = DEFAULT_MAX_COMPLEXITY,
) -> list[FunctionFinding]:
    """Return functions in one file that exceed either threshold."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    relative_root = root or path.parent
    file_name = path.relative_to(relative_root).as_posix()
    findings: list[FunctionFinding] = []
    for node, qualified_name in _qualified_functions(tree):
        start = node.lineno
        end = node.end_lineno or node.lineno
        length = end - start + 1
        complexity = _function_complexity(node)
        if length > max_lines or complexity > max_complexity:
            findings.append(
                FunctionFinding(
                    file=file_name,
                    qualified_name=qualified_name,
                    start_line=start,
                    length=length,
                    complexity=complexity,
                )
            )
    return sorted(findings, key=lambda finding: finding.key)


def _python_files(root: Path, scan_roots: Sequence[str]) -> list[Path]:
    files: list[Path] = []
    for relative_root in scan_roots:
        directory = root / relative_root
        if not directory.exists():
            continue
        files.extend(path for path in directory.rglob("*.py") if "__pycache__" not in path.parts)
    return sorted(set(files))


def scan_repository(
    root: Path = ROOT,
    scan_roots: Sequence[str] = DEFAULT_SCAN_ROOTS,
    max_lines: int = DEFAULT_MAX_FUNCTION_LINES,
    max_complexity: int = DEFAULT_MAX_COMPLEXITY,
) -> tuple[FunctionFinding, ...]:
    """Scan production roots and return all current threshold violations."""
    findings: list[FunctionFinding] = []
    for path in _python_files(root, scan_roots):
        findings.extend(scan_file(path, root=root, max_lines=max_lines, max_complexity=max_complexity))
    return tuple(sorted(findings, key=lambda finding: finding.key))


def load_baseline(path: Path = DEFAULT_BASELINE) -> dict[str, dict[str, int]]:
    """Load the explicit historical-debt allowlist."""
    if not path.exists():
        return {}
    raw = json.loads(path.read_text(encoding="utf-8"))
    baseline = raw.get("exceptions", {})
    if not isinstance(baseline, dict):
        raise ValueError("quality baseline exceptions must be an object")
    for key, budget in baseline.items():
        if not isinstance(budget, dict) or not {"length", "complexity"} <= budget.keys():
            raise ValueError(f"invalid baseline entry: {key}")
    return baseline


def write_baseline(
    findings: Iterable[FunctionFinding],
    path: Path = DEFAULT_BASELINE,
    thresholds: dict[str, int] | None = None,
) -> None:
    """Write current findings as an explicit, reviewable debt baseline."""
    baseline = {
        "thresholds": thresholds
        or {
            "max_function_lines": DEFAULT_MAX_FUNCTION_LINES,
            "max_complexity": DEFAULT_MAX_COMPLEXITY,
        },
        "exceptions": {
            finding.key: {"length": finding.length, "complexity": finding.complexity}
            for finding in findings
        },
    }
    path.write_text(json.dumps(baseline, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def evaluate_findings(
    findings: Iterable[FunctionFinding],
    baseline: dict[str, dict[str, int]],
) -> tuple[list[str], list[str]]:
    """Compare current violations with the historical-debt baseline."""
    violations: list[str] = []
    seen: set[str] = set()
    for finding in findings:
        seen.add(finding.key)
        budget = baseline.get(finding.key)
        if budget is None:
            violations.append(
                f"new threshold violation: {finding.key} is {finding.length} lines / "
                f"complexity {finding.complexity}"
            )
            continue
        if finding.length > budget["length"] or finding.complexity > budget["complexity"]:
            violations.append(
                f"baseline budget exceeded: {finding.key} is {finding.length} lines / "
                f"complexity {finding.complexity}; allowed {budget['length']} / {budget['complexity']}"
            )
    stale = sorted(set(baseline) - seen)
    return violations, stale


def run_quality_gate(
    root: Path = ROOT,
    baseline_path: Path = DEFAULT_BASELINE,
    scan_roots: Sequence[str] = DEFAULT_SCAN_ROOTS,
) -> QualityReport:
    """Scan the repository and enforce no new, worse, or stale debt."""
    findings = scan_repository(root=root, scan_roots=scan_roots)
    violations, stale = evaluate_findings(findings, load_baseline(baseline_path))
    return QualityReport(
        findings=tuple(sorted(findings, key=lambda finding: finding.key)),
        violations=tuple(violations),
        stale=tuple(stale),
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--update-baseline",
        action="store_true",
        help="replace the baseline with the current threshold violations",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    findings = scan_repository()
    if args.update_baseline:
        write_baseline(findings)
        print(f"updated {DEFAULT_BASELINE} with {len(findings)} entries")
        return 0

    report = run_quality_gate()
    if report.ok:
        print(f"function quality gate passed ({len(report.findings)} baseline entries)")
        return 0
    for violation in report.violations:
        print(f"violation: {violation}")
    for key in report.stale:
        print(f"stale baseline entry: {key}")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
