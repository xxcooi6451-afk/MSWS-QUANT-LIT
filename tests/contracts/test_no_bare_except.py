"""D5 guard: ``quant/`` must not use bare ``except:`` (it swallows BaseException).

Bare excepts hide ``KeyboardInterrupt`` / ``SystemExit`` and mask real faults
(plan §0.4 defect D5). Use ``except Exception:`` (or something narrower) instead.
"""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCAN_ROOT = ROOT / "quant"
_BARE_EXCEPT = re.compile(r"^\s*except\s*:")


def _bare_except_lines(text: str) -> list[int]:
    return [
        number
        for number, line in enumerate(text.splitlines(), 1)
        if _BARE_EXCEPT.match(line)
    ]


def test_detector_flags_a_planted_bare_except():
    sample = "try:\n    pass\nexcept:\n    pass\n"
    assert _bare_except_lines(sample) == [3]


def test_detector_ignores_typed_and_narrow_excepts():
    sample = (
        "try:\n    pass\nexcept Exception:\n    pass\nexcept ValueError:\n    pass\n"
    )
    assert _bare_except_lines(sample) == []


def test_quant_package_has_no_bare_except():
    offenders: dict[str, list[int]] = {}
    for path in SCAN_ROOT.rglob("*.py"):
        lines = _bare_except_lines(path.read_text(encoding="utf-8"))
        if lines:
            offenders[str(path.relative_to(ROOT))] = lines
    assert not offenders, f"bare 'except:' found in {offenders}"
