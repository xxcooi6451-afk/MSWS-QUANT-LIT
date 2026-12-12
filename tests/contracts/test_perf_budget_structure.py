from pathlib import Path

from tools.code_quality_gate import scan_file

ROOT = Path(__file__).resolve().parents[2]


def test_perf_budget_summarize_is_decomposed():
    findings = scan_file(ROOT / "deploy" / "perf_budget.py", root=ROOT)
    assert not any(finding.qualified_name == "summarize" for finding in findings)
