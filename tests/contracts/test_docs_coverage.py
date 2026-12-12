"""Documentation coverage contracts (plan 7.5 文档与知识沉淀)."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
ADR_DIR = ROOT / "docs" / "adr"
ADR_INDEX = ADR_DIR / "README.md"
CODE_WIKI = ROOT / "docs" / "CODE_WIKI.md"
WIKI_PAGE = ROOT / "docs" / "wiki" / "21-upgrade-2026-modules.md"

ADR_SECTIONS = ("## 背景", "## 决定", "## 影响", "## 关联")

MODULE_READMES = {
    "quant/ml": ("attribution", "MLSelectionStrategy"),
    "quant/selection": ("signal_fusion", "fuse_decision"),
    "quant/ledger": ("audit", "PaperLedger"),
    "quant/config": ("feature_flags", "flag"),
    "scripts/deploy": ("deploy.py", "smoke.py"),
    "scripts/release": ("prepare_release.py", "release-check"),
    "k8s/overlays": ("kustomization", "VIBE_PROFILE"),
}

AUDIT_DOCS = (
    "FACTOR_MINING_ENHANCEMENT_2026.md",
    "DECISION_INTELLIGENCE_2026.md",
    "REPRODUCIBILITY_2026.md",
    "OBSERVABILITY_2026.md",
    "DATA_OPS_2026.md",
    "DEPLOY_AUTOMATION_2026.md",
    "CI_TIERS_2026.md",
    "RELEASE_ENVIRONMENTS_2026.md",
    "AUDIT_COMPLIANCE_2026.md",
    "TEAR_SHEET_2026.md",
    "DOCS_COVERAGE_2026.md",
    "RISK_PORTFOLIO_2026.md",
    "EXECUTION_TCA_2026.md",
)


# -- ADRs --------------------------------------------------------------------


def _adr_files() -> list[Path]:
    return sorted(ADR_DIR.glob("ADR-*.md"))


def test_adr_index_exists_and_documents_the_template():
    assert ADR_INDEX.exists()
    text = ADR_INDEX.read_text(encoding="utf-8")
    assert "## 索引" in text
    assert "## 模板" in text
    assert "ADR-XXXX" in text


def test_adr_files_have_required_sections_and_unique_ids():
    files = _adr_files()
    assert len(files) >= 6, (
        f"expected the upgrade ADRs to be recorded, got {len(files)}"
    )

    seen: set[str] = set()
    for path in files:
        text = path.read_text(encoding="utf-8")
        match = re.search(r"^# ADR-(\d{4})[:：]", text, flags=re.MULTILINE)
        assert match, f"{path.name} has no '# ADR-XXXX：' heading"
        assert match.group(1) not in seen, f"duplicate ADR id {match.group(1)}"
        seen.add(match.group(1))
        assert re.search(r"^- 状态：", text, flags=re.MULTILINE), path.name
        # ADR-0001/0002 predate the template and must not be rewritten
        # (see docs/adr/README.md: historical entries are immutable).
        if int(match.group(1)) < 3:
            continue
        for section in ADR_SECTIONS:
            assert section in text, f"{path.name} missing {section}"


def test_every_adr_is_listed_in_the_index():
    index = ADR_INDEX.read_text(encoding="utf-8")
    for path in _adr_files():
        assert path.name in index, f"{path.name} is not linked from the ADR index"


# -- module READMEs ----------------------------------------------------------


@pytest.mark.parametrize("directory,needles", sorted(MODULE_READMES.items()))
def test_module_readme_exists_and_names_key_entry_points(directory, needles):
    readme = ROOT / directory / "README.md"
    assert readme.exists(), f"{directory}/README.md missing"
    text = readme.read_text(encoding="utf-8")
    assert len(text.strip()) > 100, f"{directory}/README.md is too thin"
    for needle in needles:
        assert needle in text, f"{directory}/README.md does not mention {needle!r}"


# -- code wiki ---------------------------------------------------------------


def test_code_wiki_links_the_upgrade_page():
    wiki = CODE_WIKI.read_text(encoding="utf-8")
    assert "21-upgrade-2026-modules.md" in wiki
    assert WIKI_PAGE.exists()


def test_upgrade_wiki_page_indexes_new_modules():
    text = WIKI_PAGE.read_text(encoding="utf-8")
    for module in (
        "quant/ml/attribution.py",
        "quant/selection/signal_fusion.py",
        "quant/common/reproducibility.py",
        "quant/ledger/audit.py",
        "quant/config/feature_flags.py",
        "quant/data/contract_version.py",
        "scripts/deploy/",
        "scripts/release/",
        "k8s/overlays/",
    ):
        assert module in text, f"wiki page does not index {module}"
    assert "上手路径" in text


# -- operational docs --------------------------------------------------------


@pytest.mark.parametrize(
    "relative",
    ["docs/RUNBOOK.md", "docs/FEATURE_FLAGS.md", "docs/DATA_CONTRACTS.md"],
)
def test_operational_docs_exist(relative):
    assert (ROOT / relative).exists()


@pytest.mark.parametrize("name", AUDIT_DOCS)
def test_audit_delivery_docs_exist(name):
    path = ROOT / "docs" / "audit" / name
    assert path.exists(), f"missing delivery doc {name}"
    assert path.read_text(encoding="utf-8").strip()
