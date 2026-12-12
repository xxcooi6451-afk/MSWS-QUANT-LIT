"""Dashboard theme, formatting and HTML safety utilities."""
from __future__ import annotations

import html as _html
import json
from typing import Any

# Color theme
_C = {
    "primary":     "#2a3580",
    "secondary":   "#4a58a0",
    "accent":      "#1a9c5a",
    "accent_warm": "#f0a030",
    "negative":    "#d94040",
    "neutral":     "#6c7a8c",
    "bg":          "#f0f2f8",
    "white":       "#ffffff",
    "border":      "#dde3f0",
}


# HTML safety

def _esc(s: Any) -> str:
    if s is None:
        return ""
    return _html.escape(str(s), quote=True)


def _esc_json(obj: Any) -> str:
    return _html.escape(json.dumps(obj, ensure_ascii=False, default=str))


# Number formatting

def _fmt_pct(v: float | None, decimals: int = 2) -> str:
    if v is None:
        return "N/A"
    sign = "+" if v >= 0 else ""
    return f"{sign}{v * 100:.{decimals}f}%"


def _fmt_val(v: float | None, decimals: int = 2) -> str:
    if v is None:
        return "N/A"
    return f"{float(v):.{decimals}f}"


__all__ = [
    "_C", "_esc", "_esc_json", "_fmt_pct", "_fmt_val",
]
