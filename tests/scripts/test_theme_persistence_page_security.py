"""Security and generation contracts for the standalone persistence page."""
from __future__ import annotations

from pathlib import Path

from tools.security_baseline import RULES, scan_file

ROOT = Path(__file__).resolve().parents[2]
TEMPLATE = ROOT / "scripts" / "theme_persistence_page.html"


def test_template_has_no_security_baseline_findings():
    findings = list(scan_file(str(TEMPLATE), RULES))

    assert not findings, "\n".join(
        f"{item.rule} L{item.line}: {item.snippet}" for item in findings
    )


def test_generator_uses_template_and_escapes_script_end(monkeypatch, tmp_path):
    from scripts import theme_persistence_page as page

    monkeypatch.setattr(
        page,
        "_build_payload",
        lambda **_kwargs: {
            "dates": ["2026-01-30"],
            "trade_date": "2026-01-30",
            "rows": [{"label": "</script><script>alert(1)</script>"}],
            "gantt_rows": [],
            "theme_panels": [],
        },
    )
    out = tmp_path / "persistence.html"

    result = page.write_persistence_page(out=str(out))

    generated = out.read_text(encoding="utf-8")
    assert result["ok"] is True
    assert "__DATA__" not in generated
    assert "<\\/script><script>alert(1)<\\/script>" in generated
    assert '<div class="stats" id="stats"></div>' in generated
