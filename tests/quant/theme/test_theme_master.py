"""P0：theme_id 稳定 + 别名种子。"""
from __future__ import annotations

from quant.theme.master.theme_master import ThemeMasterStore, stable_theme_id


def test_stable_id_same_for_same_name():
    a = stable_theme_id("算力")
    b = stable_theme_id("算力")
    assert a == b
    assert a.startswith("THM_")


def test_rename_keeps_id(tmp_path):
    db = tmp_path / "tm.sqlite"
    st = ThemeMasterStore(db)
    row = st.upsert_theme("算力", aliases=["算力概念", "东数西算"], source="test")
    tid = row["theme_id"]
    # 同规范名再 upsert 不换 ID
    again = st.upsert_theme("算力", aliases=["算力租赁"], source="test")
    assert again["theme_id"] == tid
    assert st.resolve_id("算力概念") == tid
    assert st.resolve_id("算力租赁") == tid


def test_seed_from_alias_json(tmp_path):
    db = tmp_path / "tm.sqlite"
    st = ThemeMasterStore(db)
    out = st.seed_from_alias_json()
    assert out["ok"] is True
    assert out["canonical_n"] >= 5
    # 别名可解析
    assert st.resolve_id("AI") or st.resolve_id("人工智能")
    hit = st.resolve("AI应用") or st.resolve("人工智能")
    assert hit and hit["theme_id"].startswith("THM_")
    cov = out.get("coverage") or st.alias_coverage_report()
    assert cov["alias_n"] >= 5
    assert cov["resolved_n"] == cov["alias_n"]
    assert cov["ok"] is True
    assert cov["coverage_pct"] == 100.0


def test_alias_coverage_warns_before_seed(tmp_path):
    db = tmp_path / "tm_empty.sqlite"
    st = ThemeMasterStore(db)
    cov = st.alias_coverage_report()
    assert cov["master_n"] == 0
    assert cov["unresolved_n"] == cov["alias_n"]
    assert cov["ok"] is False


def test_register_aliases_db_only_and_persist(tmp_path):
    from quant.analysis.theme_alias import clear_alias_map_cache, load_alias_map

    db = tmp_path / "tm_ops.sqlite"
    alias_json = tmp_path / "theme_alias.json"
    alias_json.write_text(
        '{"aliases": {"旧别名": "测试题材"}}\n',
        encoding="utf-8",
    )
    st = ThemeMasterStore(db)
    # 仅索引，不落盘
    out = st.register_aliases(
        {"新别名A": "测试题材", "新别名B": "测试题材"},
        persist=False,
        path=alias_json,
        reseed=False,
    )
    assert out["ok"] is True
    assert out["persisted"] is False
    assert st.resolve_id("新别名A")
    assert st.resolve_id("测试题材")

    blocked = st.register_aliases(
        {"落盘别名": "测试题材"},
        persist=True,
        confirm=None,
        path=alias_json,
    )
    assert blocked["ok"] is False
    assert blocked["error"] == "confirm_required"

    clear_alias_map_cache()
    persisted = st.register_aliases(
        {"落盘别名": "测试题材"},
        persist=True,
        confirm="ALIAS",
        path=alias_json,
        reseed=True,
    )
    assert persisted["ok"] is True
    assert persisted["persisted"] is True
    assert (tmp_path / "theme_alias.json.bak").is_file()
    clear_alias_map_cache()
    amap = load_alias_map(str(alias_json))
    assert amap.get("落盘别名") == "测试题材"
    assert amap.get("旧别名") == "测试题材"
    assert st.resolve_id("落盘别名")
