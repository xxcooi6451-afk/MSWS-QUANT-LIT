"""Tamper-evident audit log (plan 7.3 可审计与合规).

`PaperLedger` already appends an event log, but nothing detects edits: you can
rewrite a JSONL line and the ledger still replays. :class:`AuditLog` adds a
hash chain on top of an append-only JSONL file:

* every entry stores ``prev_hash`` and its own ``hash``;
* :meth:`AuditLog.verify` recomputes the whole chain and reports the first
  mismatch, sequence gaps, or rewound timestamps;
* :func:`write_compliance_report` exports a JSON/Markdown summary for audits.

Key operations (fill / correction / cash adjustment / order state changes) can
be recorded here; the log is append-only and fsync'd on every write.
"""
from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

GENESIS_HASH = "0" * 64


def canonical_json(payload: Any) -> str:
    """Deterministic JSON used by the hash chain."""
    return json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str)


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class AuditEntry:
    """One chained audit record."""

    seq: int
    timestamp: str
    actor: str
    action: str
    subject: str = ""
    payload: dict[str, Any] = field(default_factory=dict)
    prev_hash: str = GENESIS_HASH
    hash: str = ""

    def computed_hash(self) -> str:
        return _sha256(
            canonical_json(
                {
                    "seq": self.seq,
                    "timestamp": self.timestamp,
                    "actor": self.actor,
                    "action": self.action,
                    "subject": self.subject,
                    "payload": self.payload,
                    "prev_hash": self.prev_hash,
                }
            )
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "seq": self.seq,
            "timestamp": self.timestamp,
            "actor": self.actor,
            "action": self.action,
            "subject": self.subject,
            "payload": self.payload,
            "prev_hash": self.prev_hash,
            "hash": self.hash,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> AuditEntry:
        return cls(
            seq=int(payload.get("seq", 0)),
            timestamp=str(payload.get("timestamp", "")),
            actor=str(payload.get("actor", "")),
            action=str(payload.get("action", "")),
            subject=str(payload.get("subject", "")),
            payload=dict(payload.get("payload") or {}),
            prev_hash=str(payload.get("prev_hash", GENESIS_HASH)),
            hash=str(payload.get("hash", "")),
        )


def verify_chain(entries: Sequence[AuditEntry]) -> list[str]:
    """Return integrity problems found in ``entries`` (empty = intact)."""
    problems: list[str] = []
    previous_hash = GENESIS_HASH
    previous_timestamp: str | None = None

    for index, entry in enumerate(entries):
        if entry.seq != index:
            problems.append(
                f"sequence gap at position {index}: expected seq={index}, got {entry.seq}"
            )
        if entry.prev_hash != previous_hash:
            problems.append(
                f"broken link at seq={entry.seq}: prev_hash={entry.prev_hash[:12]}… "
                f"expected {previous_hash[:12]}…"
            )
        recomputed = entry.computed_hash()
        if entry.hash != recomputed:
            problems.append(f"hash mismatch at seq={entry.seq}")
        if previous_timestamp is not None and entry.timestamp < previous_timestamp:
            problems.append(
                f"timestamp rewound at seq={entry.seq}: "
                f"{entry.timestamp} < {previous_timestamp}"
            )
        # Track the *recomputed* hash so a tampered record also surfaces as a
        # broken link on every subsequent entry.
        previous_hash = recomputed
        previous_timestamp = entry.timestamp
    return problems


@dataclass(frozen=True)
class AuditAnchor:
    """Externally kept snapshot of a chain head (plan 3.5 finding F4).

    The hash chain alone cannot detect *tail truncation*: dropping the last N
    records still leaves a self-consistent prefix. An anchor stores "at this
    moment the log had N entries ending in hash H", so a later run can prove the
    prefix is unchanged and nothing was removed.
    """

    head_hash: str = GENESIS_HASH
    entry_count: int = 0
    written_at: str = ""
    log_path: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "head_hash": self.head_hash,
            "entry_count": int(self.entry_count),
            "written_at": self.written_at,
            "log_path": self.log_path,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> AuditAnchor:
        return cls(
            head_hash=str(payload.get("head_hash", GENESIS_HASH)),
            entry_count=int(payload.get("entry_count", 0)),
            written_at=str(payload.get("written_at", "")),
            log_path=str(payload.get("log_path", "")),
        )


def write_anchor(
    entries: Iterable[AuditEntry],
    path: Path | str,
    *,
    log_path: Path | str = "",
) -> AuditAnchor:
    """Persist the current chain head to an anchor file (atomic write)."""
    items = list(entries)
    anchor = AuditAnchor(
        head_hash=items[-1].hash if items else GENESIS_HASH,
        entry_count=len(items),
        written_at=datetime.now().isoformat(timespec="seconds"),
        log_path=str(log_path),
    )
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".tmp")
    tmp.write_text(
        json.dumps(anchor.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8"
    )
    tmp.replace(target)
    return anchor


def read_anchor(path: Path | str) -> AuditAnchor:
    """Load an anchor file (raises ``FileNotFoundError`` when absent)."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    return AuditAnchor.from_dict(payload)


def verify_against_anchor(
    entries: Sequence[AuditEntry], anchor: AuditAnchor
) -> list[str]:
    """Detect tail truncation or prefix rewrite relative to ``anchor``."""
    problems: list[str] = []
    if anchor.entry_count <= 0:
        return problems  # nothing anchored yet
    if len(entries) < anchor.entry_count:
        problems.append(
            f"锚点截断：锚点记录 {anchor.entry_count} 条，当前仅 {len(entries)} 条"
        )
        return problems
    anchored_entry = entries[anchor.entry_count - 1]
    if anchored_entry.hash != anchor.head_hash:
        problems.append(
            f"锚点不匹配：第 {anchor.entry_count} 条哈希 "
            f"{anchored_entry.hash[:12]}… != 锚点 {anchor.head_hash[:12]}…"
        )
    return problems


class AuditLog:
    """Append-only, hash-chained JSONL audit log."""

    def __init__(self, path: Path | str):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    # -- reading -------------------------------------------------------------

    def entries(self) -> list[AuditEntry]:
        if not self.path.exists():
            return []
        parsed: list[AuditEntry] = []
        for line in self.path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                parsed.append(AuditEntry.from_dict(json.loads(line)))
            except json.JSONDecodeError:
                continue
        return parsed

    @property
    def head_hash(self) -> str:
        entries = self.entries()
        return entries[-1].hash if entries else GENESIS_HASH

    def verify(self) -> list[str]:
        return verify_chain(self.entries())

    def anchor(self, path: Path | str) -> AuditAnchor:
        """Write the current head to an external anchor file."""
        return write_anchor(self.entries(), path, log_path=self.path)

    def verify_anchor(self, path: Path | str) -> list[str]:
        """Check this log against an anchor (truncation / prefix rewrite)."""
        return verify_against_anchor(self.entries(), read_anchor(path))

    # -- writing -------------------------------------------------------------

    def append(
        self,
        actor: str,
        action: str,
        *,
        subject: str = "",
        payload: Mapping[str, Any] | None = None,
        timestamp: str | None = None,
    ) -> AuditEntry:
        entries = self.entries()
        entry = AuditEntry(
            seq=len(entries),
            timestamp=timestamp or datetime.now().isoformat(timespec="microseconds"),
            actor=str(actor),
            action=str(action),
            subject=str(subject),
            payload=dict(payload or {}),
            prev_hash=entries[-1].hash if entries else GENESIS_HASH,
        )
        entry = AuditEntry(**{**entry.__dict__, "hash": entry.computed_hash()})
        with open(self.path, "a", encoding="utf-8") as handle:
            handle.write(canonical_json(entry.to_dict()) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        return entry


def summarise(entries: Iterable[AuditEntry]) -> dict[str, Any]:
    """Counts and time range used by the compliance report."""
    items = list(entries)
    by_action: dict[str, int] = {}
    by_actor: dict[str, int] = {}
    for entry in items:
        by_action[entry.action] = by_action.get(entry.action, 0) + 1
        by_actor[entry.actor] = by_actor.get(entry.actor, 0) + 1
    return {
        "total_entries": len(items),
        "by_action": dict(sorted(by_action.items())),
        "by_actor": dict(sorted(by_actor.items())),
        "first_timestamp": items[0].timestamp if items else None,
        "last_timestamp": items[-1].timestamp if items else None,
        "head_hash": items[-1].hash if items else GENESIS_HASH,
    }


def write_compliance_report(
    log: AuditLog,
    path: Path | str,
    *,
    also_markdown: bool = True,
    anchor_path: Path | str | None = None,
) -> list[Path]:
    """Export the audit summary + chain status (plan 7.3 deliverable).

    With ``anchor_path`` set this also maintains an external head anchor
    (plan 3.5 finding F4): the first run creates it, later runs verify against
    it so a truncated tail is detected.
    """
    entries = log.entries()
    problems = verify_chain(entries)
    anchor_status: str | None = None
    anchor_problems: list[str] = []
    if anchor_path is not None:
        anchor_file = Path(anchor_path)
        if anchor_file.exists():
            anchor_problems = verify_against_anchor(entries, read_anchor(anchor_file))
            anchor_status = "broken" if anchor_problems else "ok"
        else:
            write_anchor(entries, anchor_file, log_path=log.path)
            anchor_status = "created"
    report = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "log_path": str(log.path),
        "chain_status": "intact" if not problems else "broken",
        "problems": problems,
        "anchor_path": str(anchor_path) if anchor_path is not None else None,
        "anchor_status": anchor_status,
        "anchor_problems": anchor_problems,
        **summarise(entries),
    }

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    written = [target]

    if also_markdown:
        lines = [
            "# 审计合规报告",
            "",
            f"- 生成时间：{report['generated_at']}",
            f"- 日志路径：`{report['log_path']}`",
            f"- 链条状态：**{report['chain_status']}**",
            f"- 条目总数：{report['total_entries']}",
            f"- 时间范围：{report['first_timestamp']} → {report['last_timestamp']}",
            f"- 最新哈希：`{report['head_hash'][:16]}…`",
            "",
            "## 按动作统计",
            "",
        ]
        if anchor_path is not None:
            lines.insert(
                8,
                f"- 外置锚点：`{anchor_path}`（{report['anchor_status']}）",
            )
        lines += [f"- `{action}`：{count}" for action, count in report["by_action"].items()]
        lines += ["", "## 按操作者统计", ""]
        lines += [f"- `{actor}`：{count}" for actor, count in report["by_actor"].items()]
        if problems:
            lines += ["", "## 完整性问题", ""]
            lines += [f"- {problem}" for problem in problems]
        if anchor_problems:
            lines += ["", "## 锚点问题", ""]
            lines += [f"- {problem}" for problem in anchor_problems]
        markdown_path = target.with_suffix(".md")
        markdown_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        written.append(markdown_path)

    return written


__all__ = [
    "GENESIS_HASH",
    "AuditAnchor",
    "AuditEntry",
    "AuditLog",
    "canonical_json",
    "read_anchor",
    "verify_chain",
    "verify_against_anchor",
    "write_anchor",
    "summarise",
    "write_compliance_report",
]
