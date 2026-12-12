from pathlib import Path

from tools.code_quality_gate import scan_file

ROOT = Path(__file__).resolve().parents[2]


def test_snapshot_data_preparer_is_decomposed():
    findings = scan_file(
        ROOT / "home" / "snapshot_worker" / "data_preparer.py", root=ROOT
    )
    assert not any(
        finding.qualified_name == "prepare_source_dir" for finding in findings
    )
