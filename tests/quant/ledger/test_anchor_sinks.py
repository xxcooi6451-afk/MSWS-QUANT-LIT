"""Plan 3.5 F4 last mile: ship the audit anchor off-host."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from quant.ledger.anchor_sinks import (
    FileAnchorSink,
    MultiAnchorSink,
    WebhookAnchorSink,
    build_anchor_sinks,
)
from quant.ledger.audit import AuditAnchor


@pytest.fixture()
def sink_dir():
    root = Path(__file__).resolve().parent / "_anchor_sink_tmp"
    if root.exists():
        shutil.rmtree(root)
    root.mkdir(parents=True)
    yield root
    shutil.rmtree(root, ignore_errors=True)


def _anchor() -> AuditAnchor:
    return AuditAnchor(
        head_hash="a" * 64, entry_count=7, written_at="2026-11-14T01:00:00",
        log_path="runs/audit.jsonl",
    )


def test_file_sink_writes_the_anchor(sink_dir):
    target = sink_dir / "offsite" / "anchor.json"
    assert FileAnchorSink(target).publish(_anchor()) is True

    payload = json.loads(target.read_text(encoding="utf-8"))
    assert payload["head_hash"] == "a" * 64
    assert payload["entry_count"] == 7
    assert not list(target.parent.glob("*.tmp"))  # atomic write cleaned up


def test_file_sink_returns_false_instead_of_raising(sink_dir):
    blocker = sink_dir / "blocker"
    blocker.write_text("not a directory", encoding="utf-8")
    assert FileAnchorSink(blocker / "anchor.json").publish(_anchor()) is False


def test_webhook_sink_posts_the_anchor_via_injected_transport():
    sent: list[tuple[str, dict]] = []

    def transport(url, payload):
        sent.append((url, payload))
        return True

    sink = WebhookAnchorSink("https://example.test/anchor", transport=transport)
    assert sink.publish(_anchor()) is True
    assert sent[0][0] == "https://example.test/anchor"
    assert sent[0][1]["entry_count"] == 7


def test_webhook_sink_swallows_transport_failures():
    def boom(_url, _payload):
        raise RuntimeError("network down")

    sink = WebhookAnchorSink("https://example.test/anchor", transport=boom)
    assert sink.publish(_anchor()) is False


def test_webhook_sink_requires_a_url():
    with pytest.raises(ValueError):
        WebhookAnchorSink("", transport=lambda _url, _payload: True)
    with pytest.raises(ValueError):
        # the ledger layer owns no network code: a transport must be injected
        WebhookAnchorSink("https://example.test/a", transport=None)


def test_multi_sink_succeeds_when_any_sink_accepts(sink_dir):
    def failing_transport(_url, _payload):
        return False

    ok = FileAnchorSink(sink_dir / "anchor.json")
    bad = WebhookAnchorSink("https://example.test/anchor", transport=failing_transport)
    multi = MultiAnchorSink([bad, ok])

    assert multi.publish(_anchor()) is True
    assert (sink_dir / "anchor.json").exists()

    results = multi.per_sink_results(_anchor())
    assert results["webhook"] is False
    assert results["file"] is True


def test_multi_sink_fails_when_every_sink_fails():
    def failing_transport(_url, _payload):
        return False

    multi = MultiAnchorSink([
        WebhookAnchorSink("https://example.test/a", transport=failing_transport),
        WebhookAnchorSink("https://example.test/b", transport=failing_transport),
    ])
    assert multi.publish(_anchor()) is False


def test_build_anchor_sinks_from_configuration(sink_dir):
    assert build_anchor_sinks() is None

    only_file = build_anchor_sinks(file_path=sink_dir / "a.json")
    assert isinstance(only_file, FileAnchorSink)

    both = build_anchor_sinks(
        file_path=sink_dir / "a.json",
        webhook_url="https://example.test/a",
        transport=lambda _url, _payload: True,
    )
    assert isinstance(both, MultiAnchorSink)
    assert {sink.name for sink in both.sinks} == {"file", "webhook"}

    with pytest.raises(ValueError):
        build_anchor_sinks(webhook_url="https://example.test/a")
