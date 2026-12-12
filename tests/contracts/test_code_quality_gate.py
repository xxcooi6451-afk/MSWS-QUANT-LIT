from importlib import import_module
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
GATE_MODULE = ROOT / "tools" / "code_quality_gate.py"
BASELINE = ROOT / "tools" / "code_quality_baseline.json"


def _gate():
    assert GATE_MODULE.exists(), "code quality gate module is missing"
    return import_module("tools.code_quality_gate")


def _hot_source(length=85, if_count=21):
    lines = ["def hot():", "    value = 0"]
    for index in range(if_count):
        lines.extend([f"    if value == {index}:", "        value += 1"])
    while len(lines) < length:
        lines.append("    value += 0")
    return "\n".join(lines) + "\n"


def test_quality_gate_has_machine_readable_thresholds():
    gate = _gate()
    assert gate.DEFAULT_MAX_FUNCTION_LINES == 80
    assert gate.DEFAULT_MAX_COMPLEXITY == 20
    assert gate.DEFAULT_BASELINE == BASELINE
    assert gate.DEFAULT_SCAN_ROOTS == ("quant", "deploy", "home", "tools", "scripts")


def test_scan_reports_long_or_complex_functions(tmp_path):
    gate = _gate()
    source = tmp_path / "sample.py"
    source.write_text(_hot_source(), encoding="utf-8")

    findings = gate.scan_file(source)

    assert len(findings) == 1
    finding = findings[0]
    assert finding.file == "sample.py"
    assert finding.qualified_name == "hot"
    assert finding.length == 85
    assert finding.complexity == 22


def test_baseline_locks_existing_debt_and_blocks_growth(tmp_path):
    gate = _gate()
    source = tmp_path / "sample.py"
    source.write_text(_hot_source(), encoding="utf-8")
    findings = gate.scan_file(source)
    baseline = {"sample.py::hot": {"length": 85, "complexity": 22}}

    violations, stale = gate.evaluate_findings(findings, baseline)
    assert violations == []
    assert stale == []

    grown = gate.scan_file(source)
    grown = [gate.FunctionFinding(**{**vars(grown[0]), "length": 86})]
    violations, stale = gate.evaluate_findings(grown, baseline)
    assert len(violations) == 1
    assert "baseline budget" in violations[0]
    assert stale == []


def test_baseline_reports_stale_entries_after_refactor(tmp_path):
    gate = _gate()
    source = tmp_path / "sample.py"
    source.write_text("def small():\n    return 1\n", encoding="utf-8")
    findings = gate.scan_file(source)
    baseline = {"sample.py::hot": {"length": 85, "complexity": 22}}

    violations, stale = gate.evaluate_findings(findings, baseline)

    assert violations == []
    assert stale == ["sample.py::hot"]


def test_current_repository_is_clean_under_quality_baseline():
    gate = _gate()
    report = gate.run_quality_gate(ROOT)

    assert not report.violations
    assert not report.stale
    assert report.ok, "repository must stay within its reviewed quality baseline"
