"""Repair corrupted ``formula`` fields in the persisted factor manifest.

Background: ``_formula()`` used to substitute the window via a bare
``template.replace("n", str(n))``, which also rewrote the letter ``n`` inside
identifiers. Stored formulas therefore contain artefacts such as
``pct_cha20ge`` / ``rolli20g_std`` instead of ``pct_change`` / ``rolling_std``.

The code path is fixed; this script rewrites already-persisted metadata so the
catalog / detail pages show correct formulas again.

Usage:
    python scripts/repair_factor_formulas.py            # dry run (default)
    python scripts/repair_factor_formulas.py --apply    # write changes
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from quant.services.factor_mining import _FORMULAS  # noqa: E402

# identifier with a window number glued into the middle: rolli20g_std / pct_cha20ge
_CORRUPT = re.compile(r"[A-Za-z]+\d+[A-Za-z]+")
DEFAULT_MANIFEST = ROOT / "data" / "factor" / "manifest.json"


def corrected_formula(name: str, window: object, current: str) -> str | None:
    """Return the repaired formula, or None when it cannot be derived."""
    template = _FORMULAS.get(name.rsplit("_", 1)[0])
    if template is None or window is None:
        return None
    fixed = template.replace("{n}", str(window))
    return fixed if fixed != current else None


def repair(manifest_path: Path, *, apply: bool) -> dict:
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    records = data.get("factors", {})
    fixed: list[tuple[str, str, str]] = []
    skipped: list[str] = []

    for key, record in records.items():
        meta = record.get("meta") or {}
        current = meta.get("formula") or ""
        if not _CORRUPT.search(current):
            continue
        name = meta.get("operator") or record.get("id") or key
        window = meta.get("window")
        repaired = corrected_formula(str(name), window, current)
        if repaired is None:
            skipped.append(f"{key}: {current}")
            continue
        fixed.append((key, current, repaired))
        if apply:
            meta["formula"] = repaired
            record["meta"] = meta

    if apply and fixed:
        backup = manifest_path.with_suffix(".json.bak")
        shutil.copy2(manifest_path, backup)
        manifest_path.write_text(
            json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"backup written: {backup.name}")

    return {"fixed": fixed, "skipped": skipped}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--apply", action="store_true",
                        help="write changes (default is a dry run)")
    args = parser.parse_args()

    if not args.manifest.exists():
        print(f"manifest not found: {args.manifest}")
        return 1

    result = repair(args.manifest, apply=args.apply)
    print(f"corrupted formulas found: {len(result['fixed'])}")
    for key, before, after in result["fixed"][:20]:
        print(f"  {key}\n    - {before}\n    + {after}")
    if len(result["fixed"]) > 20:
        print(f"  ... and {len(result['fixed']) - 20} more")
    if result["skipped"]:
        print(f"left unchanged (no template): {len(result['skipped'])}")
        for item in result["skipped"][:10]:
            print(f"  {item}")
    if not args.apply and result["fixed"]:
        print("dry run only; re-run with --apply to persist")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
