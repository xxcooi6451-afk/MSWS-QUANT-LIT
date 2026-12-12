"""Publish an audit-chain anchor off-host (plan 3.5 finding F4, last mile).

A local anchor only proves "the prefix did not change on *this* host" — an
attacker with write access to the same volume can rewrite both the log and the
anchor. Shipping the anchor to storage the attacker does not control (object
store, ticket system, mail) turns it into a real external commitment.

The sinks mirror the alerting subsystem's design: a tiny protocol, an injectable
transport for tests, and best-effort semantics — publishing must never raise, it
only returns success.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from quant.ledger.audit import AuditAnchor


class AnchorSink(Protocol):
    """Anything that can publish an anchor (returns success)."""

    name: str

    def publish(self, anchor: AuditAnchor) -> bool:  # pragma: no cover - protocol
        ...


class FileAnchorSink:
    """Copy the anchor to another path (e.g. a mounted object-store bucket)."""

    name = "file"

    def __init__(self, path: str | Path):
        self.path = Path(path)

    def publish(self, anchor: AuditAnchor) -> bool:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(self.path.suffix + ".tmp")
            tmp.write_text(
                json.dumps(anchor.to_dict(), ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            tmp.replace(self.path)
        except Exception:
            return False
        else:
            return True


class WebhookAnchorSink:
    """POST the anchor to a webhook (object store gateway / ticket bot / mail relay)."""

    name = "webhook"

    def __init__(self, url: str, *, transport):
        """``transport`` is required: ``quant/ledger`` must not perform network I/O.

        Pass ``quant.services.anchor_transport.post_json`` in production; tests
        inject a fake so nothing hits the wire.
        """
        if not url:
            raise ValueError("anchor webhook url is required")
        if transport is None:
            raise ValueError("webhook anchor sink requires a transport")
        self.url = url
        self._transport = transport

    def publish(self, anchor: AuditAnchor) -> bool:
        try:
            return bool(self._transport(self.url, anchor.to_dict()))
        except Exception:
            return False


class MultiAnchorSink:
    """Fan out to several sinks; succeeds if at least one accepted the anchor."""

    name = "multi"

    def __init__(self, sinks: list[AnchorSink]):
        self.sinks = list(sinks)

    def publish(self, anchor: AuditAnchor) -> bool:
        results = [sink.publish(anchor) for sink in self.sinks]
        return any(results)

    def per_sink_results(self, anchor: AuditAnchor) -> dict[str, bool]:
        return {sink.name: sink.publish(anchor) for sink in self.sinks}


def build_anchor_sinks(
    *,
    file_path: str | None = None,
    webhook_url: str | None = None,
    transport=None,
) -> AnchorSink | None:
    """Build a sink from configuration (``None`` when nothing is configured).

    A webhook sink needs an explicit ``transport`` — the ledger layer owns no
    network code (see ``tests/contracts/test_engine_no_network.py``).
    """
    sinks: list[AnchorSink] = []
    if file_path:
        sinks.append(FileAnchorSink(file_path))
    if webhook_url:
        if transport is None:
            raise ValueError(
                "webhook sinks require a transport, e.g. "
                "quant.services.anchor_transport.post_json"
            )
        sinks.append(WebhookAnchorSink(webhook_url, transport=transport))
    if not sinks:
        return None
    return sinks[0] if len(sinks) == 1 else MultiAnchorSink(sinks)


__all__ = [
    "AnchorSink",
    "FileAnchorSink",
    "MultiAnchorSink",
    "WebhookAnchorSink",
    "build_anchor_sinks",
]
