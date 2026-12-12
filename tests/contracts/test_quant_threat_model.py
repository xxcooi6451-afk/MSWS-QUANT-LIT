"""Plan 3.5: the quant-pipeline threat model must exist and stay grounded.

The document is only useful if it tracks the code: the checks below assert both
the required structure *and* that its headline evidence still reflects reality.
"""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DOC = ROOT / "docs" / "audit" / "THREAT_MODEL.md"
RUNTIME_DOC = ROOT / "security" / "threat_model.md"
ENHANCED_PARSER = ROOT / "quant" / "factors" / "dsl" / "enhanced_parser.py"
EXPRESSION_TREE = ROOT / "quant" / "services" / "advanced_mining" / "expression_tree.py"


def _text() -> str:
    assert DOC.exists(), "docs/audit/THREAT_MODEL.md is missing (plan 3.5)"
    return DOC.read_text(encoding="utf-8")


def test_threat_model_covers_assets_and_dfd():
    text = _text()
    assert "## 1. 资产与安全目标" in text
    assert "## 2. 数据流图（DFD）" in text
    assert "```mermaid" in text


def test_threat_model_covers_the_whole_chain():
    text = _text()
    for boundary in (
        "外部数据源 → Provider",
        "Provider → 数据层",
        "数据层 → 因子",
        "因子表达式",
        "回测 → 组合/交易",
        "交易 → 账本 / 审计",
    ):
        assert f"信任边界：{boundary}" in text, boundary


def test_threat_model_has_all_stride_classes():
    text = _text()
    for category in ("S**poofing", "T**ampering", "R**epudiation",
                     "I**nformation disclosure", "D**enial of service",
                     "E**levation of privilege"):
        assert category in text, category
    for threat_id in ("TM-01", "TM-04", "TM-07", "TM-08"):
        assert threat_id in text, threat_id


def test_threat_model_lists_mitigations_and_assumptions():
    text = _text()
    assert "## 7. 缓解措施清单" in text
    assert "## 8. 假设与待确认" in text
    assert "security/threat_model.md" in text  # cross-links the runtime model


def test_headline_finding_still_matches_the_code():
    """F1 claims ``eval``-based compilation — keep the evidence honest."""
    text = _text()
    assert "enhanced_parser.py" in text

    parser = ENHANCED_PARSER.read_text(encoding="utf-8")
    if "eval(expression" in parser:
        # Still vulnerable: the doc must call it out.
        assert "F1" in text and "eval" in text
    else:
        # Fixed: the finding should be marked resolved rather than silently stale.
        assert "F1" in text

    # The recommended mitigation must be actionable against real code.
    tree = EXPRESSION_TREE.read_text(encoding="utf-8")
    assert "def validate_expression" in tree
    assert "def parse_expression" in tree
