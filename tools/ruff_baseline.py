"""Ruff baseline ratchet.

The repository has a large number of historical Ruff findings. This script
keeps the existing debt frozen by ``file::rule`` counts and fails only when a
change adds a new finding or increases an existing count.

Usage:
    python tools/ruff_baseline.py --update
    python tools/ruff_baseline.py quant tests scripts
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASELINE = ROOT / "tools" / "ruff_baseline.json"
DEFAULT_TARGETS = ("quant", "tests", "scripts")


def _run_ruff(targets: list[str]) -> Counter[str]:
    command = [
        sys.executable,
        "-m",
        "ruff",
        "check",
        *targets,
        "--output-format=json",
    ]
    process = subprocess.run(
        command,
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if process.returncode not in (0, 1):
        raise SystemExit(process.stderr or process.stdout or "ruff failed")
    try:
        payload = json.loads(process.stdout)
    except json.JSONDecodeError as exc:
        detail = process.stderr.strip() or str(exc)
        raise SystemExit(f"could not parse ruff JSON: {detail}") from exc

    counts: Counter[str] = Counter()
    for finding in payload:
        filename = Path(str(finding.get("filename", ""))).resolve()
        try:
            relative = filename.relative_to(ROOT).as_posix()
        except ValueError:
            relative = filename.as_posix()
        code = str(finding.get("code") or "UNKNOWN")
        counts[f"{relative}::{code}"] += 1
    return counts


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("targets", nargs="*", default=list(DEFAULT_TARGETS))
    parser.add_argument("--update", action="store_true")
    args = parser.parse_args()
    targets = args.targets or list(DEFAULT_TARGETS)

    current = _run_ruff(targets)
    if args.update:
        BASELINE.write_text(
            json.dumps(dict(sorted(current.items())), indent=2, sort_keys=True)
            + "\n",
            encoding="utf-8",
        )
        print(f"wrote {BASELINE} ({sum(current.values())} findings)")
        return 0

    if not BASELINE.exists():
        print(f"missing {BASELINE}; run with --update first", file=sys.stderr)
        return 2
    baseline = json.loads(BASELINE.read_text(encoding="utf-8"))
    regressions: list[tuple[str, int, int]] = []
    for key, count in sorted(current.items()):
        previous = int(baseline.get(key, 0))
        if count > previous:
            regressions.append((key, previous, count))

    if regressions:
        print("ruff baseline regression:")
        for key, previous, count in regressions[:50]:
            print(f"  {key}: {previous} -> {count}")
        print(f"total regressions: {len(regressions)}")
        return 1

    print(
        f"ruff baseline OK: {sum(current.values())} findings, "
        "no new or increased violations"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
