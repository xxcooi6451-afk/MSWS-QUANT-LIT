"""Security baseline scanner for deploy/quant/frontend sources."""
from __future__ import annotations

import argparse
import ast
import json
import os
import re
import sys
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field


@dataclass
class Rule:
    rid: str
    severity: str
    desc: str
    regex: re.Pattern
    extensions: tuple = field(default_factory=lambda: (".py",))


@dataclass
class Finding:
    rule: str
    severity: str
    desc: str
    file: str
    line: int
    snippet: str


RULES = [
    Rule("PY_EVAL", "critical", "eval/exec/compile dynamic execution",
         re.compile(r"(?<![\w.])\b(eval|exec|compile)\s*\(")),
    Rule("PY_DYNAMIC_EXEC", "critical", "dynamic __import__ call",
         re.compile(r"(?<![\w.])\b__import__\s*\(")),
    Rule("PY_PICKLE_LOADS", "high", "unsafe deserialization",
         re.compile(r"\b(?:pickle|marshal)\.loads?\s*\(|\byaml\.load\s*\((?!.*Loader)")),
    Rule("PY_OPEN_NO_ENCODING", "low", "open(...) write mode without encoding",
         re.compile(r"open\s*\([^)]*['\"][wa]\+?['\"]\s*\)")),
    Rule("JS_INNERHTML", "high", ".innerHTML assignment outside VibeUtils.setHTML",
         re.compile(r"\.innerHTML\s*=\s*"),
         (".js", ".html", ".mjs", ".ts", ".tsx", ".jsx")),
    Rule("JS_TEMPLATE_UNSAFE_INTERPOLATION", "high",
         "unsafe HTML template interpolation",
         re.compile(r"\$\{"),
         (".js", ".html", ".mjs", ".ts", ".tsx", ".jsx")),
    Rule("COOKIE_NO_HTTPONLY", "high", "Set-Cookie without HttpOnly",
         re.compile(r"['\"]?Set-Cookie['\"]?", re.IGNORECASE), (".py",)),
    Rule("CORS_WILDCARD", "medium", "Access-Control-Allow-Origin wildcard",
         re.compile(r"Access-Control-Allow-Origin:\s*\*", re.IGNORECASE)),
    Rule("JS_EVAL", "critical", "frontend eval() / new Function()",
         re.compile(r"\beval\s*\(|new\s+Function\s*\("),
         (".js", ".html", ".mjs", ".ts", ".tsx", ".jsx")),
    Rule("PY_UNVERIFIED_TLS", "critical",
         "unverified TLS or disabled certificate verification",
         re.compile(
             r"ssl\s*\.\s*_create_unverified_context"
             r"|ssl\s*\.\s*CERT_NONE"
             r"|\bverify\s*=\s*False\b"
         )),
]

RULE_ALLOWLIST = {
    "tools/security_baseline.py": {"PY_DYNAMIC_EXEC", "PY_EVAL"},
    "tools/run_verification.py": {"PY_DYNAMIC_EXEC"},
    # Reviewed local cache exceptions. These files load owner-controlled cache
    # artifacts; the migration to Parquet/JSON is tracked in the repair plan.
    "quant/factors/mining/gp_v2/distributed/persistent_cache.py": {"PY_PICKLE_LOADS"},
    "quant/factors/mining/gp_v2/evaluation/vectorized_eval.py": {"PY_PICKLE_LOADS"},
    "quant/factors/mining/gp_v2/initialization/transfer_seeding.py": {"PY_PICKLE_LOADS"},
    "quant/services/advanced_mining/panel_cache.py": {"PY_PICKLE_LOADS"},
}


SAFE_INTERPOLATION_FUNCTIONS = {
    "esc", "Number", "fmt", "fmtAmount", "parseInt", "parseFloat"
}


def line_at(text: str, position: int) -> int:
    return text.count("\n", 0, position) + 1


def split_top_level_ternary(expr: str) -> tuple[str, str, str] | None:
    depth = 0
    quote: str | None = None
    escape = False
    question: int | None = None

    for i, char in enumerate(expr):
        if escape:
            escape = False
            continue
        if quote is not None:
            if char == chr(92):
                escape = True
            elif char == quote:
                quote = None
            continue
        if char in ('"', "'", "`"):
            quote = char
        elif char in "([{":
            depth += 1
        elif char in ")]}":
            depth -= 1
        elif char == "?" and depth == 0 and question is None:
            question = i
        elif char == ":" and depth == 0 and question is not None:
            return expr[:question], expr[question + 1:i], expr[i + 1:]
    return None


def is_safe_call(expr: str) -> bool:
    match = re.fullmatch(r"([A-Za-z_$][\w$]*)\s*\((.*)\)", expr, re.DOTALL)
    if not match or match.group(1) not in SAFE_INTERPOLATION_FUNCTIONS:
        return False
    depth = 0
    quote: str | None = None
    escape = False
    for char in match.group(2):
        if escape:
            escape = False
            continue
        if quote is not None:
            if char == chr(92):
                escape = True
            elif char == quote:
                quote = None
        elif char in ('"', "'", "`"):
            quote = char
        elif char in "([{":
            depth += 1
        elif char in ")]}":
            depth -= 1
            if depth < 0:
                return False
    return depth == 0 and quote is None


def is_safe_atom(expr: str) -> bool:
    expr = expr.strip()
    return bool(
        not expr
        or re.fullmatch(r"'[^']*'|\"[^\"]*\"|`[^`]*`", expr, re.DOTALL)
        or re.fullmatch(r"-?\d+(?:\.\d+)?", expr)
        or expr in {"true", "false", "null", "undefined"}
        or re.fullmatch(r"[A-Za-z_$][\w$]*\.length", expr)
        or is_safe_call(expr)
        or re.fullmatch(
            r"(?:[A-Za-z_$][\w$]*(?:\.length)?|-?\d+(?:\.\d+)?)"
            r"(?:\s*[-+*/%]\s*(?:[A-Za-z_$][\w$]*(?:\.length)?|-?\d+(?:\.\d+)?))+",
            expr,
        )
    )


def is_safe_template_expression(expr: str) -> bool:
    expr = expr.strip()
    ternary = split_top_level_ternary(expr)
    if ternary is not None:
        _, true_expr, false_expr = ternary
        return (
            is_safe_template_expression(true_expr)
            and is_safe_template_expression(false_expr)
        )
    if is_safe_atom(expr):
        return True

    depth = 0
    quote: str | None = None
    escape = False
    start = 0
    parts: list[str] = []
    has_top_level_plus = False
    for i, char in enumerate(expr):
        if escape:
            escape = False
            continue
        if quote is not None:
            if char == chr(92):
                escape = True
            elif char == quote:
                quote = None
            continue
        if char in ('"', "'", "`"):
            quote = char
        elif char in "([{":
            depth += 1
        elif char in ")]}":
            depth -= 1
        elif char == "+" and depth == 0:
            parts.append(expr[start:i])
            start = i + 1
            has_top_level_plus = True
    parts.append(expr[start:])
    if not has_top_level_plus:
        return False
    return all(is_safe_template_expression(part) for part in parts)


def interpolation_expressions(text: str) -> Iterable[tuple[int, str]]:
    start = text.find("${")
    while start != -1:
        index = start + 2
        depth = 0
        quote: str | None = None
        escape = False
        end: int | None = None
        while index < len(text):
            char = text[index]
            if escape:
                escape = False
            elif quote is not None:
                if char == chr(92):
                    escape = True
                elif char == quote:
                    quote = None
            elif char in ('"', "'", "`"):
                quote = char
            elif char in "([{":
                depth += 1
            elif char == "}" and depth == 0:
                end = index
                break
            elif char == "}":
                depth -= 1
            index += 1
        if end is None:
            return
        yield start, text[start + 2:end]
        start = text.find("${", end + 1)


def is_approved_set_html_sink(path: str, text: str, position: int) -> bool:
    normalized = os.path.normpath(path).replace(os.sep, "/")
    if not normalized.endswith("deploy/frontend/js/utils.js"):
        return False
    match = re.search(r"function\s+setHTML\s*\([^)]*\)\s*{", text)
    if not match:
        return False
    depth = 0
    quote: str | None = None
    escape = False
    for index in range(match.end() - 1, len(text)):
        char = text[index]
        if escape:
            escape = False
        elif quote is not None:
            if char == chr(92):
                escape = True
            elif char == quote:
                quote = None
        elif char in ('"', "'", "`"):
            quote = char
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return match.end() - 1 <= position < index
    return False


def code_text_without_python_comments(text: str) -> tuple[str, list[int]]:
    in_docstring = False
    lines: list[str] = []
    line_numbers: list[int] = []
    for line_number, line in enumerate(text.splitlines(), 1):
        stripped = line.lstrip()
        if stripped.startswith(('"""', "'''")):
            in_docstring = not in_docstring
            continue
        if in_docstring or stripped.startswith("#"):
            continue
        lines.append(line)
        line_numbers.append(line_number)
    return "\n".join(lines), line_numbers


def cookie_findings(path: str, text: str) -> Iterable[Finding]:
    rule = next(rule for rule in RULES if rule.rid == "COOKIE_NO_HTTPONLY")
    code_text, line_numbers = code_text_without_python_comments(text)
    for match in rule.regex.finditer(code_text):
        chunk = code_text[match.start():match.start() + 200]
        if "csrftoken" in chunk.lower():
            continue
        if not re.search(r"\b(?:Path|Max-Age|Expires)\b", chunk, re.IGNORECASE):
            continue
        if "httponly" not in chunk.lower():
            code_line = code_text.count("\n", 0, match.start()) + 1
            yield Finding(rule.rid, rule.severity, rule.desc, path,
                          line_numbers[code_line - 1],
                          chunk[:160].replace("\n", " | "))


def inner_html_findings(path: str, text: str) -> Iterable[Finding]:
    rule = next(rule for rule in RULES if rule.rid == "JS_INNERHTML")
    for match in rule.regex.finditer(text):
        if is_approved_set_html_sink(path, text, match.start()):
            continue
        line = line_at(text, match.start())
        yield Finding(rule.rid, rule.severity, rule.desc, path, line,
                      text.splitlines()[line - 1].strip()[:160])


def python_dynamic_findings(path: str, text: str) -> Iterable[Finding]:
    """AST-accurate eval/exec/compile/__import__ detection."""
    try:
        tree = ast.parse(text, filename=path)
    except SyntaxError:
        return
    rules = {rule.rid: rule for rule in RULES}
    lines = text.splitlines()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name):
            continue
        name = node.func.id
        if name in {"eval", "exec", "compile"}:
            rule = rules["PY_EVAL"]
        elif name == "__import__":
            rule = rules["PY_DYNAMIC_EXEC"]
        else:
            continue
        normalized_path = os.path.normpath(path).replace(os.sep, "/")
        if rule.rid in RULE_ALLOWLIST.get(normalized_path, set()):
            continue
        snippet = lines[node.lineno - 1].strip()[:160] if node.lineno else ""
        yield Finding(rule.rid, rule.severity, rule.desc, path, node.lineno, snippet)


def template_findings(path: str, text: str) -> Iterable[Finding]:
    rule = next(
        rule for rule in RULES
        if rule.rid == "JS_TEMPLATE_UNSAFE_INTERPOLATION"
    )
    for position, expression in interpolation_expressions(text):
        if is_safe_template_expression(expression):
            continue
        yield Finding(rule.rid, rule.severity, rule.desc, path,
                      line_at(text, position), expression.strip()[:160])


def scan_file(path: str, rules: list[Rule]) -> Iterable[Finding]:
    try:
        with open(path, encoding="utf-8", errors="replace") as file:
            text = file.read()
    except OSError:
        return

    extension = os.path.splitext(path)[1]
    if extension == ".py":
        yield from cookie_findings(path, text)
        yield from python_dynamic_findings(path, text)
    if extension in {".js", ".html", ".mjs", ".ts", ".tsx", ".jsx"}:
        yield from inner_html_findings(path, text)
        yield from template_findings(path, text)

    for line_number, line in enumerate(text.splitlines(), 1):
        stripped = line.lstrip()
        if stripped.startswith("#"):
            continue
        for rule in rules:
            normalized_path = os.path.normpath(path).replace(os.sep, "/")
            if rule.rid in RULE_ALLOWLIST.get(normalized_path, set()):
                continue
            if rule.rid in {
                "COOKIE_NO_HTTPONLY",
                "JS_INNERHTML",
                "JS_TEMPLATE_UNSAFE_INTERPOLATION",
                "PY_EVAL",
                "PY_DYNAMIC_EXEC",
            }:
                continue
            if extension not in rule.extensions or not rule.regex.search(line):
                continue
            yield Finding(rule.rid, rule.severity, rule.desc, path,
                          line_number, stripped[:160])


def scan_dir(root: str, extra_extensions: tuple = ()) -> list[Finding]:
    extensions = {".py", ".js", ".html", ".mjs", ".ts", ".tsx", ".jsx"}
    extensions.update(extra_extensions)
    findings: list[Finding] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [
            name for name in dirnames
            if name not in {"__pycache__", "node_modules", ".git", ".venv", "venv", "dist"}
        ]
        for filename in filenames:
            if os.path.splitext(filename)[1] not in extensions:
                continue
            findings.extend(scan_file(os.path.join(dirpath, filename), RULES))
    return findings


def render_human(findings: list[Finding], by_severity: dict[str, int]) -> str:
    lines = ["─" * 60,
             f" 安全基线扫描报告 — 共 {len(findings)} 项发现",
             "─" * 60, "按严重度:"]
    for severity in ("critical", "high", "medium", "low", "info"):
        if by_severity.get(severity):
            lines.append(f"  {severity:<10} {by_severity[severity]:>4}")
    if not findings:
        lines.append("\n[OK] clean")
        return "\n".join(lines)

    by_file: dict[str, list[Finding]] = {}
    for finding in findings:
        by_file.setdefault(finding.file, []).append(finding)
    lines.append("\n按文件:")
    for file_path, group in sorted(by_file.items()):
        lines.append(f"\n>>> {file_path}")
        for finding in group[:20]:
            lines.append(f"   [{finding.severity:<8}] {finding.rule} "
                         f"L{finding.line}: {finding.snippet}")
        if len(group) > 20:
            lines.append(f"   ... 还有 {len(group) - 20} 项")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

    parser = argparse.ArgumentParser(description="vibe-trading security baseline")
    parser.add_argument(
        "roots",
        nargs="*",
        default=["deploy", "quant", "home", "scripts", "tools"],
    )
    parser.add_argument("--json", metavar="PATH")
    parser.add_argument("--strict", action="store_true")
    parser.add_argument("--ignore", action="append", default=[], metavar="RULE")
    args = parser.parse_args(argv)

    all_findings: list[Finding] = []
    for root in args.roots:
        if os.path.isdir(root):
            all_findings.extend(scan_dir(root))
    ignored = set(args.ignore)
    findings = [item for item in all_findings if item.rule not in ignored]
    by_severity: dict[str, int] = {}
    for finding in findings:
        by_severity[finding.severity] = by_severity.get(finding.severity, 0) + 1

    if args.json:
        report = {
            "total": len(findings),
            "by_severity": by_severity,
            "findings": [asdict(finding) for finding in findings],
        }
        directory = os.path.dirname(os.path.abspath(args.json))
        try:
            os.makedirs(directory or ".", exist_ok=True)
            with open(args.json, "w", encoding="utf-8") as file:
                json.dump(report, file, ensure_ascii=False, indent=2)
        except OSError as exc:
            print(f"[security_baseline] write report failed: {exc}", file=sys.stderr)
            return 2
        print(f"已写入: {args.json} ({len(findings)} 项)")

    print(render_human(findings, by_severity))
    blockers = by_severity.get("critical", 0) + by_severity.get("high", 0)
    if args.strict:
        blockers += by_severity.get("medium", 0) + by_severity.get("low", 0)
    return 1 if blockers else 0


if __name__ == "__main__":
    sys.exit(main())
