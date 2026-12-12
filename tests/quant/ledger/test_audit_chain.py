"""Hash-chained audit log and compliance report (plan 7.3)."""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from quant.ledger.audit import (
    GENESIS_HASH,
    AuditLog,
    summarise,
    verify_chain,
    write_compliance_report,
)

ROOT = Path(__file__).resolve().parents[3]
CLI = ROOT / "compliance" / "audit_report.py"


def _run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    """Run the CLI with UTF-8 capture, including on a GBK Windows host."""
    return subprocess.run(
        [sys.executable, str(CLI), *args],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )


@pytest.fixture()
def audit_dir():
    root = Path(__file__).resolve().parent / "_audit_tmp"
    if root.exists():
        shutil.rmtree(root)
    root.mkdir(parents=True)
    yield root
    shutil.rmtree(root, ignore_errors=True)


def _seeded_log(audit_dir: Path, count: int = 3) -> AuditLog:
    log = AuditLog(audit_dir / "audit.jsonl")
    for index in range(count):
        log.append(
            "tester",
            "apply_fill",
            subject=f"60051{index}",
            payload={"quantity": 100 * (index + 1)},
            timestamp=f"2026-11-09T10:00:0{index}",
        )
    return log


# -- chain integrity ---------------------------------------------------------


def test_append_builds_a_verifiable_chain(audit_dir):
    log = _seeded_log(audit_dir)
    entries = log.entries()
    assert [entry.seq for entry in entries] == [0, 1, 2]
    assert entries[0].prev_hash == GENESIS_HASH
    assert entries[1].prev_hash == entries[0].hash
    assert entries[2].prev_hash == entries[1].hash
    assert log.head_hash == entries[-1].hash
    assert verify_chain(entries) == []
    assert log.verify() == []


def test_tampering_with_a_record_is_detected(audit_dir):
    log = _seeded_log(audit_dir)
    lines = log.path.read_text(encoding="utf-8").splitlines()
    tampered = json.loads(lines[1])
    tampered["payload"]["quantity"] = 999_999
    lines[1] = json.dumps(tampered, ensure_ascii=False, sort_keys=True)
    log.path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    problems = log.verify()
    assert any("hash mismatch at seq=1" in problem for problem in problems)
    assert any("broken link at seq=2" in problem for problem in problems)


def test_deleting_a_record_creates_a_sequence_gap(audit_dir):
    log = _seeded_log(audit_dir)
    lines = log.path.read_text(encoding="utf-8").splitlines()
    del lines[1]
    log.path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    assert any("sequence gap" in problem for problem in log.verify())


def test_reordering_records_is_detected(audit_dir):
    log = _seeded_log(audit_dir)
    lines = log.path.read_text(encoding="utf-8").splitlines()
    lines[0], lines[1] = lines[1], lines[0]
    log.path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    assert log.verify()


def test_timestamp_rewind_is_detected(audit_dir):
    log = _seeded_log(audit_dir)
    log.append(
        "tester",
        "apply_fill",
        subject="X",
        timestamp="2020-01-01T00:00:00",
    )
    assert any("timestamp rewound" in problem for problem in log.verify())


def test_empty_log_verifies_and_summarises(audit_dir):
    log = AuditLog(audit_dir / "empty.jsonl")
    assert log.entries() == []
    assert log.verify() == []
    assert log.head_hash == GENESIS_HASH
    assert summarise([])["total_entries"] == 0


# -- ledger integration ------------------------------------------------------


def test_paper_ledger_writes_chained_audit_records(audit_dir):
    from quant.ledger.paper import PaperLedger
    from quant.ledger.port import CashAdjustmentEvent, CorrectionEvent

    class _Fill:
        security_id = "600519"
        side = "buy"
        quantity = 100
        fill_price = 10.0
        commission = 5.0

    ledger = PaperLedger(
        1_000_000,
        event_log_path=audit_dir / "ledger.jsonl",
        audit_log_path=audit_dir / "audit.jsonl",
    )
    assert ledger.apply_fill(_Fill())
    ledger.apply_cash_adjustment(CashAdjustmentEvent(delta=123.0, reason="对账"))
    ledger.apply_correction(
        CorrectionEvent(
            corrects="ledger-fill-1",
            security_id="600519",
            side="sell",
            quantity=100,
            fill_price=10.0,
            commission=0.0,
            reason="撤销成交",
        )
    )

    log = AuditLog(audit_dir / "audit.jsonl")
    actions = [entry.action for entry in log.entries()]
    assert actions == ["apply_fill", "apply_cash_adjustment", "apply_correction"]
    assert log.verify() == []
    assert log.entries()[0].payload["quantity"] == 100


def test_ledger_without_audit_path_still_works(audit_dir):
    from quant.ledger.paper import PaperLedger

    class _Fill:
        security_id = "600519"
        side = "buy"
        quantity = 100
        fill_price = 10.0
        commission = 0.0

    ledger = PaperLedger(1_000_000, event_log_path=audit_dir / "ledger.jsonl")
    assert ledger.apply_fill(_Fill())
    assert not (audit_dir / "audit.jsonl").exists()


# -- compliance report + CLI -------------------------------------------------


def test_compliance_report_summarises_and_writes_files(audit_dir):
    log = _seeded_log(audit_dir)
    written = write_compliance_report(log, audit_dir / "report.json")
    assert len(written) == 2

    payload = json.loads((audit_dir / "report.json").read_text(encoding="utf-8"))
    assert payload["chain_status"] == "intact"
    assert payload["total_entries"] == 3
    assert payload["by_action"] == {"apply_fill": 3}
    assert payload["by_actor"] == {"tester": 3}
    assert payload["problems"] == []

    markdown = (audit_dir / "report.md").read_text(encoding="utf-8")
    assert "审计合规报告" in markdown
    assert "链条状态" in markdown


def test_compliance_report_flags_tampering(audit_dir):
    log = _seeded_log(audit_dir)
    lines = log.path.read_text(encoding="utf-8").splitlines()
    lines[0] = lines[0].replace('"quantity": 100', '"quantity": 777')
    log.path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    write_compliance_report(log, audit_dir / "report.json")
    payload = json.loads((audit_dir / "report.json").read_text(encoding="utf-8"))
    assert payload["chain_status"] == "broken"
    assert payload["problems"]


def test_cli_reports_intact_and_broken_logs(audit_dir):
    log = _seeded_log(audit_dir)
    ok = _run_cli("--log", str(log.path))
    assert ok.returncode == 0, ok.stderr
    assert "chain intact" in ok.stdout
    assert (audit_dir / "audit_report.json").exists()

    text = log.path.read_text(encoding="utf-8").replace('"quantity": 100', '"quantity": 1')
    log.path.write_text(text, encoding="utf-8")
    broken = _run_cli("--log", str(log.path), "--json-only")
    assert broken.returncode == 1
    assert "BROKEN" in broken.stdout


def test_cli_missing_log_is_an_error(audit_dir):
    result = _run_cli("--log", str(audit_dir / "nope.jsonl"))
    assert result.returncode == 1
    assert result.stderr is not None
    assert "log not found" in result.stderr


# -- external head anchor (plan 3.5 finding F4) ------------------------------


def _truncate_tail(log, drop: int = 1) -> None:
    lines = log.path.read_text(encoding="utf-8").splitlines()
    log.path.write_text("\n".join(lines[:-drop]) + "\n", encoding="utf-8")


def test_anchor_detects_tail_truncation_the_chain_alone_misses(audit_dir):
    log = _seeded_log(audit_dir)
    anchor_path = audit_dir / "audit_anchor.json"
    log.anchor(anchor_path)

    _truncate_tail(log, drop=1)

    # The (now shorter) prefix is internally consistent — no chain problem...
    assert log.verify() == []
    # ...but the anchor still proves a record went missing.
    problems = log.verify_anchor(anchor_path)
    assert any("锚点截断" in problem for problem in problems)


def test_anchor_allows_growth(audit_dir):
    log = _seeded_log(audit_dir)
    anchor_path = audit_dir / "audit_anchor.json"
    log.anchor(anchor_path)

    log.append("tester", "apply_fill", subject="600519", payload={"quantity": 400})
    assert log.verify_anchor(anchor_path) == []


def test_anchor_detects_a_rebuilt_chain(audit_dir):
    """A rewrite that recomputes every hash still breaks the anchor."""
    log = _seeded_log(audit_dir)
    anchor_path = audit_dir / "audit_anchor.json"
    log.anchor(anchor_path)

    # Same length, different content, valid hashes for the rewritten records.
    log.path.unlink()
    rebuilt = AuditLog(log.path)
    for index in range(3):
        rebuilt.append(
            "tester",
            "apply_fill",
            subject=f"60051{index}",
            payload={"quantity": 999 * (index + 1)},
            timestamp=f"2026-11-09T10:00:0{index}",
        )

    assert rebuilt.verify() == []  # internally consistent...
    problems = rebuilt.verify_anchor(anchor_path)
    assert any("锚点不匹配" in problem for problem in problems)


def test_compliance_report_creates_then_checks_the_anchor(audit_dir):
    log = _seeded_log(audit_dir)
    anchor_path = audit_dir / "audit_anchor.json"

    write_compliance_report(log, audit_dir / "r1.json", anchor_path=anchor_path)
    first = json.loads((audit_dir / "r1.json").read_text(encoding="utf-8"))
    assert first["anchor_status"] == "created"
    assert first["anchor_problems"] == []
    assert anchor_path.exists()

    write_compliance_report(log, audit_dir / "r2.json", anchor_path=anchor_path)
    second = json.loads((audit_dir / "r2.json").read_text(encoding="utf-8"))
    assert second["anchor_status"] == "ok"

    _truncate_tail(log, drop=1)
    write_compliance_report(log, audit_dir / "r3.json", anchor_path=anchor_path)
    third = json.loads((audit_dir / "r3.json").read_text(encoding="utf-8"))
    assert third["anchor_status"] == "broken"
    assert third["anchor_problems"]


def test_cli_anchor_flags_a_truncated_log(audit_dir):
    log = _seeded_log(audit_dir)
    anchor_path = audit_dir / "audit_anchor.json"

    first = _run_cli(
        "--log", str(log.path), "--anchor", str(anchor_path), "--json-only",
    )
    assert first.returncode == 0, first.stderr
    assert "anchor ok" in first.stdout

    _truncate_tail(log, drop=1)
    second = _run_cli(
        "--log", str(log.path), "--anchor", str(anchor_path), "--json-only",
    )
    assert second.returncode == 1
    assert second.stderr is not None
    assert "锚点截断" in second.stderr


def test_cli_publishes_the_anchor_to_an_offsite_sink(audit_dir):
    log = _seeded_log(audit_dir)
    anchor_path = audit_dir / "audit_anchor.json"
    sink_path = audit_dir / "offsite" / "anchor.json"

    result = _run_cli(
        "--log", str(log.path),
        "--anchor", str(anchor_path),
        "--anchor-sink-file", str(sink_path),
        "--json-only",
    )
    assert result.returncode == 0, result.stderr
    assert "anchor published via file: True" in result.stdout

    local = json.loads(anchor_path.read_text(encoding="utf-8"))
    offsite = json.loads(sink_path.read_text(encoding="utf-8"))
    assert offsite == local


def test_cli_fails_when_the_offsite_sink_rejects(audit_dir):
    log = _seeded_log(audit_dir)
    blocker = audit_dir / "blocker"
    blocker.write_text("not a directory", encoding="utf-8")

    result = _run_cli(
        "--log", str(log.path),
        "--anchor", str(audit_dir / "audit_anchor.json"),
        "--anchor-sink-file", str(blocker / "anchor.json"),
        "--json-only",
    )
    assert result.returncode == 1
    assert result.stderr is not None
    assert "异地导出失败" in result.stderr
