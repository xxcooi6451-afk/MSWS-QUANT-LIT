from pathlib import Path

from tools.code_quality_gate import scan_file

ROOT = Path(__file__).resolve().parents[2]


def test_backfill_history_build_mapping_is_decomposed():
    findings = scan_file(ROOT / "home" / "backfill_history.py", root=ROOT)
    assert not any(finding.qualified_name == "build_mapping" for finding in findings)
