"""Factor-mining prompt catalog absorbed from lightgbm_quant_2026.

Provides theme templates that can be injected into
:func:`build_proposal_messages` via ``extra_instructions`` / ``market_context``.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

_RESOURCE = Path(__file__).resolve().parent / "resources" / "factor-mining-prompts.md"

_HEADING_RE = re.compile(
    r"^###\s+(?P<num>\d+)\.\s*(?P<title>.+?)\s*$",
    re.MULTILINE,
)
_FENCE_RE = re.compile(r"```(.*?)```", re.DOTALL)


@dataclass(frozen=True)
class FactorPromptTheme:
    id: int
    title: str
    body: str

    def as_extra_instructions(self) -> str:
        return (
            f"Theme focus ({self.id}. {self.title}):\n"
            f"{self.body.strip()}\n"
            "Adapt the idea into the allowed factor grammar JSON proposals; "
            "do not emit free-form Python unless asked."
        )


@lru_cache(maxsize=1)
def load_themes(path: str | None = None) -> tuple[FactorPromptTheme, ...]:
    text = Path(path or _RESOURCE).read_text(encoding="utf-8")
    matches = list(_HEADING_RE.finditer(text))
    themes: list[FactorPromptTheme] = []
    for i, m in enumerate(matches):
        start = m.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        chunk = text[start:end]
        fence = _FENCE_RE.search(chunk)
        body = (fence.group(1) if fence else chunk).strip()
        themes.append(
            FactorPromptTheme(
                id=int(m.group("num")),
                title=m.group("title").strip(),
                body=body,
            )
        )
    return tuple(themes)


def get_theme(theme_id: int) -> FactorPromptTheme:
    for theme in load_themes():
        if theme.id == theme_id:
            return theme
    raise KeyError(f"unknown factor prompt theme id={theme_id}")


def list_theme_titles() -> list[tuple[int, str]]:
    return [(t.id, t.title) for t in load_themes()]


def theme_extra_instructions(theme_id: int) -> str:
    return get_theme(theme_id).as_extra_instructions()


__all__ = [
    "FactorPromptTheme",
    "get_theme",
    "list_theme_titles",
    "load_themes",
    "theme_extra_instructions",
]
