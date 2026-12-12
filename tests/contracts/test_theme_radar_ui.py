"""Theme radar frontend refresh contracts."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_theme_refresh_has_loading_guard_and_stale_reload():
    text = (ROOT / "deploy" / "frontend" / "js" / "theme_radar.js").read_text(
        encoding="utf-8"
    )

    assert "let _themeLoading = false;" in text
    assert "if (_themeLoading) return;" in text
    assert "finally {" in text
    assert "_themeLoading = false;" in text
    assert "async function ensureThemeRadarFresh()" in text
    assert "_asofLagging(persistAsof, ladderDate)" in text
    assert "_asofLagging(radarAsof, ladderDate)" in text
    assert "ensureThemeRadarFresh();" in text


def test_persistence_uses_top10_and_exposes_refresh_details():
    text = (ROOT / "deploy" / "frontend" / "js" / "theme_radar.js").read_text(
        encoding="utf-8"
    )

    assert "/api/theme/persistence?n=30&top_n=10" in text
    assert "/api/theme/persistence/page?n=30&top_n=10" in text
    assert "/api/theme/persistence?n=30&top_n=30" not in text
    assert "/api/theme/persistence/page?n=30&top_n=30" not in text
    assert "const em = res.em_fill || ladder.em_fill || {};" in text
    assert "const stillStale = td && td < today;" in text
    assert "东财补窗" in text
    assert "仍落后日历日" in text


def test_theme_script_cache_version_is_updated():
    text = (ROOT / "deploy" / "frontend" / "views" / "app.html").read_text(
        encoding="utf-8"
    )

    assert '<script src="/js/theme_radar.js?v=20261202persist10"></script>' in text
