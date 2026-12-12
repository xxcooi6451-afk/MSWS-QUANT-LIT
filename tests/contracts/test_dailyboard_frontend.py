"""Daily research board frontend refresh contracts."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_stale_cache_forces_targeted_rerun():
    text = (ROOT / "deploy" / "frontend" / "js" / "research.js").read_text(
        encoding="utf-8"
    )

    assert "cached.ladder_asof || cached.target_asof" in text
    assert "const stale = !!cached.stale" in text
    assert "force = true;" in text
    assert "targetAsof = ladderDate || String(cached.target_asof" in text
    assert "renderDailyBoard(cached);" in text
    assert "asof: targetAsof || undefined" in text
    assert "已对齐天梯" in text


def test_dailyboard_post_retries_csrf_once_with_health():
    text = (ROOT / "deploy" / "frontend" / "js" / "research.js").read_text(
        encoding="utf-8"
    )

    assert "async function _postDailyBoardRun(body)" in text
    assert "e.message === 'csrf_error'" in text
    assert "API.get('/api/health'" in text
    assert text.count("API.post('/api/research/dailyboard/run', body") == 2
    assert "timeoutMs: 600000" in text


def test_dailyboard_script_cache_version_is_updated():
    text = (ROOT / "deploy" / "frontend" / "views" / "app.html").read_text(
        encoding="utf-8"
    )

    assert '<script src="/js/research.js?v=20261203dailyfresh1"></script>' in text
