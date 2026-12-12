"""Run the versioned research-system benchmark and write its replayable report."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from quant.research.benchmark import DEFAULT_MANIFEST, ResearchBenchmark  # noqa: E402


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=("core", "statistical"), default="core")
    parser.add_argument("--null-repeats", type=int, default=1000)
    parser.add_argument("--signal-repeats", type=int, default=24)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--work-dir", type=Path)
    parser.add_argument("--historical-snapshot", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    """Execute all requested scenarios; statistical failures are never skipped."""
    args = _parser().parse_args(argv)
    report = ResearchBenchmark(
        args.manifest, work_dir=args.work_dir,
    ).run(
        suite=args.suite,
        null_repeats=args.null_repeats,
        signal_repeats=args.signal_repeats,
        historical_snapshot=args.historical_snapshot,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    null = report["synthetic"]["null"]
    print(json.dumps({
        "suite": report["suite"],
        "output": str(args.output),
        "summary_sha256": report["summary_sha256"],
        "null_repeats": null["n_sequences"],
        "fwer": null["fwer"],
        "fwer_ci_95": null["fwer_ci_95"],
        "fdr": null["fdr"],
        "historical_snapshot_status": report["historical_snapshot"]["status"],
        "core_suite_complete": report["acceptance"]["core_suite_complete"],
        "production_active_approved": False,
    }, ensure_ascii=False, indent=2))
    acceptance_key = (
        "core_suite_complete" if args.suite == "core"
        else "statistical_gate_passed"
    )
    return 0 if report["acceptance"][acceptance_key] else 2


if __name__ == "__main__":
    raise SystemExit(main())
