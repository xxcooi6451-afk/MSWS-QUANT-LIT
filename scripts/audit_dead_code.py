"""Static audit for the "exists but never runs" class of defects.

Motivated by a series of findings where modules were written but never wired
up (a dead Ray backend, an unused adaptive operator selector, an
import-side-effect script inside a source package). Checks:

1. Module-level ``def`` whose first parameter is ``self``/``cls``
   (an indentation bug: the method was never inside a class).
2. Modules with zero references anywhere else in the repository.
3. ``test_*.py`` / ``*_test.py`` files living inside a source package
   (pytest may not collect them; importing them executes side effects).
4. Wrapper classes that shadow an inner object's attributes but do not
   expose them (heuristic: a class holding ``self.evaluator = X`` and
   delegating ``set_data`` but not the private fields callers read).

Usage:
    python scripts/audit_dead_code.py [--root PATH] [--scope DIR ...]
                                      [--fail-on-findings]
"""

from __future__ import annotations

import argparse
import ast
import contextlib
import re
import sys
from pathlib import Path

SKIP_DIRS = {
    ".git", "node_modules", "__pycache__", ".venv", "venv", "build",
    "dist", ".mypy_cache", ".pytest_cache", "TradingAgents-CN-main",
    "SETS-main", ".test_artifacts",
}

# Directories whose modules are discovered dynamically (plugin/zoo style), so
# textual reference counting does not apply to them.
DYNAMIC_DISCOVERY_DIRS = {
    "zoo",            # quant/factors_zoo/zoo/** loaded via iter_alphas()
    "templates",      # template dirs loaded by name
}

# Files that are meant to be executed directly rather than imported.
ENTRYPOINT_SUFFIXES = (
    "_cli.py", "_report.py", "_dashboard.py", "_runner.py", "fix_", "do_",
    "backfill_", "repair_", "bench_", "download_", "quality_", "run_",
)

# Directories that are not "library" code: run directly, or archived.
NON_LIBRARY_DIRS = {
    "scripts", "tests", "test", "_legacy_attic", "migrations", "examples",
    "docs",
}


def iter_py_files(root: Path, scopes):
    bases = [root / s for s in scopes] if scopes else [root]
    for base in bases:
        if not base.exists():
            continue
        for p in base.rglob("*.py"):
            if any(part in SKIP_DIRS for part in p.parts):
                continue
            yield p


_MODULE_PATH_RE = re.compile(r"^[A-Za-z_][\w]*(\.[A-Za-z_][\w]*)+$")


def collect_code_references(path: Path):
    """Identifiers actually referenced in *code*, ignoring comments.

    Raw text search counts mentions inside comments and prose docstrings --
    a module described as "ported from X" would look referenced. This walks
    the AST instead and collects:
      * ``Name`` / ``Attribute`` identifiers
      * names bound by ``import`` / ``from ... import``
      * string literals that fully look like a dotted module path
        (so ``importlib.import_module("pkg.mod")`` still counts)
    """
    try:
        tree = ast.parse(path.read_text(encoding="utf-8", errors="ignore"))
    except SyntaxError:
        return set()

    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            names.add(node.id)
        elif isinstance(node, ast.Attribute):
            names.add(node.attr)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                parts = alias.name.split(".")
                names.add(parts[0])
                names.add(parts[-1])
                if alias.asname:
                    names.add(alias.asname)
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                parts = node.module.split(".")
                names.add(parts[0])
                names.add(parts[-1])
            for alias in node.names:
                # ``from pkg import mod as alias`` -- record BOTH the original
                # module name and the alias, otherwise the referenced module
                # looks unreferenced.
                names.add(alias.name)
                if alias.asname:
                    names.add(alias.asname)
        elif (
            isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and _MODULE_PATH_RE.match(node.value.strip())
        ):
            names.add(node.value.strip().split(".")[-1])
    return names


def _is_dynamic_discovery(p: Path) -> bool:
    return any(part in DYNAMIC_DISCOVERY_DIRS for part in p.parts)


def _is_entrypoint(p: Path) -> bool:
    if p.name.endswith(ENTRYPOINT_SUFFIXES):
        return True
    return any(p.name.startswith(prefix)
               for prefix in ("fix_", "do_", "backfill_", "repair_",
                              "bench_", "download_", "quality_", "run_"))


def check_module_level_self(files):
    """Module-level functions taking self/cls (mis-indented methods)."""
    findings = []
    for p in files:
        try:
            tree = ast.parse(p.read_text(encoding="utf-8", errors="ignore"))
        except SyntaxError as e:
            findings.append((str(p), e.lineno or 0, "syntax-error", str(e)))
            continue
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                args = node.args.args
                if args and args[0].arg in ("self", "cls"):
                    findings.append(
                        (str(p), node.lineno, "module-level-self",
                         f"def {node.name}({args[0].arg}, ...)"))
    return findings


def check_zero_reference(files, test_files):
    """Split candidate modules into two distinct categories.

    * **no-reference**  -- nothing anywhere mentions the module
    * **test-only**     -- only the test tree references it, i.e. it is
      covered but has no production caller

    The second category is usually the more actionable one: the code is not
    "dead" (it is tested) but nothing ships it.
    """
    no_ref, test_only = [], []
    prod_refs = {p: collect_code_references(p) for p in files}
    test_refs = {p: collect_code_references(p) for p in test_files}

    for p in files:
        if p.name == "__init__.py":
            continue
        if _is_dynamic_discovery(p) or _is_entrypoint(p):
            continue
        if any(part in NON_LIBRARY_DIRS for part in p.parts):
            continue
        if p.name.startswith("test_") or p.name.endswith("_test.py"):
            continue
        stem = p.stem

        used_in_prod = any(
            stem in refs for q, refs in prod_refs.items() if q != p)
        if used_in_prod:
            continue

        covering = [q for q, refs in test_refs.items() if stem in refs]
        if covering:
            test_only.append(
                (str(p), 0, "test-only",
                 f"no production caller; covered by {len(covering)} test file(s), "
                 f"e.g. {covering[0].name}"))
        else:
            no_ref.append(
                (str(p), 0, "no-reference",
                 "nothing references this module"))
    return no_ref + test_only


def check_stray_tests(root, files):
    """test_*.py living under a source package rather than a tests/ dir."""
    del root
    findings = []
    for p in files:
        name = p.name
        if not (name.startswith("test_") or name.endswith("_test.py")):
            continue
        parts = set(p.parts)
        if "tests" in parts or "test" in parts:
            continue
        findings.append((str(p), 0, "stray-test",
                         "test file inside a source package"))
    return findings


def check_delegating_wrapper_before_use(files):
    """Thin wrappers that forward ``set_data`` but define no ``@property``.

    Deliberately narrow: the earlier, broader heuristic produced ~270 mostly
    false positives, which makes the report unusable. This version only
    reports a wrapper that
      * assigns an inner collaborator in ``__init__``, AND
      * forwards ``set_data`` to that collaborator, AND
      * defines no ``@property`` at all,

    so the fix is trivial to eyeball: add the missing pass-throughs (or
    confirm the wrapper is never used through private attributes).

    Treat the output as a REVIEW SHORTLIST rather than confirmed defects: a
    large orchestrator that happens to own an evaluator will also match.
    The check earns its place because it catches the real case in this repo
    (a wrapper whose callers read ``_factor_panel`` off it).
    """
    findings = []
    for p in files:
        try:
            tree = ast.parse(p.read_text(encoding="utf-8", errors="ignore"))
        except SyntaxError:
            continue
        for node in tree.body:
            if not isinstance(node, ast.ClassDef):
                continue
            inners = [
                sub.targets[0].attr
                for sub in ast.walk(node)
                if isinstance(sub, ast.Assign) and len(sub.targets) == 1
                and isinstance(sub.targets[0], ast.Attribute)
                and isinstance(sub.targets[0].value, ast.Name)
                and sub.targets[0].value.id == "self"
            ]
            if not inners:
                continue
            forwards = any(
                isinstance(sub, ast.Attribute) and sub.attr == "set_data"
                and isinstance(sub.value, ast.Attribute)
                and isinstance(sub.value.value, ast.Name)
                and sub.value.value.id == "self"
                and sub.value.attr in inners
                for sub in ast.walk(node)
            )
            if not forwards:
                continue
            has_property = any(
                isinstance(sub, ast.FunctionDef)
                and any(isinstance(d, ast.Name) and d.id == "property"
                        for d in sub.decorator_list)
                for sub in node.body
            )
            if not has_property:
                shown = inners if len(inners) <= 4 else (
                    inners[:4] + [f"... +{len(inners) - 4} more"])
                findings.append(
                    (str(p), node.lineno, "wrapper-no-passthrough",
                     f"class {node.name} forwards set_data to {shown} and defines no "
                     "@property"))
    return findings


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=None)
    ap.add_argument("--scope", nargs="*", default=None)
    ap.add_argument("--fail-on-findings", action="store_true")
    args = ap.parse_args()

    root = Path(args.root).resolve() if args.root else \
        Path(__file__).resolve().parents[1]
    scopes = args.scope or ["quant", "deploy", "dashboard/backend", "scripts"]

    files = list(iter_py_files(root, scopes))
    # The test tree is analysed separately so we can tell "no caller at all"
    # apart from "has no production caller".
    test_files = list(iter_py_files(root, ["tests"]))

    sections = [
        ("Module-level def with self/cls", check_module_level_self(files)),
        ("Unreferenced / test-only modules",
         check_zero_reference(files, test_files)),
        ("Stray test files in source packages", check_stray_tests(root, files)),
        ("Delegating wrappers with no @property at all",
         check_delegating_wrapper_before_use(files)),
    ]

    total = 0
    print("# Dead-code audit")
    print()
    print(f"Scanned {len(files)} python files under: {', '.join(scopes)}")
    print()
    for title, findings in sections:
        print(f"## {title} ({len(findings)})")
        print()
        for path, line, kind, detail in findings[:40]:
            rel = Path(path)
            with contextlib.suppress(ValueError):
                rel = rel.relative_to(root)
            loc = f"{rel}:{line}" if line else str(rel)
            print(f"- `{loc}` [{kind}] {detail}")
        if len(findings) > 40:
            print(f"- ... and {len(findings) - 40} more")
        if not findings:
            print("_none_")
        print()
        total += len(findings)

    print("## Summary")
    print()
    print(f"Total findings: {total}")

    if args.fail_on_findings and total:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
