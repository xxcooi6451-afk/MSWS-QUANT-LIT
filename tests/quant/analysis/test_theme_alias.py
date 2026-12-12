"""题材别名归一单测。"""
from __future__ import annotations

from quant.analysis.theme_alias import normalize_daily_items, normalize_theme_label
from quant.theme.master.theme_master import ThemeMasterStore


def test_normalize_basic_and_alias():
    assert normalize_theme_label("白酒概念") == "白酒"
    assert normalize_theme_label("雅江") == "雅江水电"
    assert normalize_theme_label("DeepSeek概念") == "AI应用"
    assert normalize_theme_label("福建自贸区") == "海峡西岸"
    assert normalize_theme_label("") == ""


def test_normalize_daily_items_merge():
    items = [
        {
            "label": "雅江", "zt_count": 2, "max_lbts": 2,
            "avg_turnover": 10, "stocks": [{"code": "1"}],
        },
        {
            "label": "雅江水电", "zt_count": 3, "max_lbts": 4,
            "avg_turnover": 12, "stocks": [{"code": "2"}],
        },
        {"label": "无关", "zt_count": 1, "max_lbts": 1, "avg_turnover": 5},
    ]
    out = normalize_daily_items(items)
    by = {x["label"]: x for x in out}
    assert "雅江水电" in by
    assert by["雅江水电"]["zt_count"] == 5
    assert by["雅江水电"]["max_lbts"] == 4
    codes = {s["code"] for s in by["雅江水电"].get("stocks") or []}
    assert codes == {"1", "2"}


def test_normalize_daily_items_attach_theme_id(tmp_path):
    st = ThemeMasterStore(tmp_path / "tm.sqlite")
    st.seed_from_alias_json()
    items = [
        {"label": "雅江", "zt_count": 1, "max_lbts": 1},
        {"label": "AI", "zt_count": 2, "max_lbts": 2},
    ]
    out = normalize_daily_items(items, attach_theme_id=True, theme_store=st)
    by = {x["label"]: x for x in out}
    assert by["雅江水电"]["theme_id"].startswith("THM_")
    assert by["AI应用"]["theme_id"].startswith("THM_")
