"""题材挖掘：纯函数 + JSON 抽取 + 证据核对（零网络）。"""

from __future__ import annotations

import json

from quant.analysis import theme_mine as tm


def test_filter_tdx_concepts_drops_noise_and_huge_gn():
    concepts = [
        {
            "name": "人工智能",
            "kind": "GN",
            "member_count": 2000,
            "concept_id": "GN:人工智能",
        },
        {"name": "含B股", "kind": "GN", "member_count": 70, "concept_id": "GN:含B股"},
        {
            "name": "智能家居",
            "kind": "GN",
            "member_count": 292,
            "concept_id": "GN:智能家居",
        },
        {"name": "家电", "kind": "HY", "member_count": 80, "concept_id": "HY:家电"},
        {
            "name": "昨日涨停",
            "kind": "FG",
            "member_count": 30,
            "concept_id": "FG:昨日涨停",
        },
    ]
    kept = tm._filter_tdx_concepts(concepts, limit=10)
    names = {c["name"] for c in kept}
    assert "智能家居" in names
    assert "家电" in names
    assert "含B股" not in names
    assert "昨日涨停" not in names
    assert "人工智能" not in names  # too wide


def test_extract_json_from_fenced_and_raw():
    raw = {
        "primary_themes": [{"name": "家电出海", "confidence": 0.8}],
        "narrative": "x",
    }
    assert tm._extract_json(json.dumps(raw, ensure_ascii=False))["narrative"] == "x"
    fenced = "```json\n" + json.dumps(raw, ensure_ascii=False) + "\n```"
    assert tm._extract_json(fenced)["primary_themes"][0]["name"] == "家电出海"
    noisy = "研判如下：\n" + json.dumps(raw, ensure_ascii=False) + "\n完"
    assert tm._extract_json(noisy)["narrative"] == "x"


def test_build_user_prompt_includes_evidence_ids():
    stock = {
        "code": "000521",
        "name": "长虹美菱",
        "tdx_concepts": [
            {
                "name": "智能家居",
                "kind": "GN",
                "member_count": 292,
                "concept_id": "GN:智能家居",
            },
        ],
        "zt_history": [{"date": "2026-11-17", "lbts": 2}],
        "on_ladder": {
            "lbts": 2,
            "theme": "家电",
            "board_type": "换手板",
            "date": "2026-11-17",
        },
    }
    prompt = tm.build_user_prompt(stock)
    assert "000521" in prompt
    assert "智能家居" in prompt
    assert "可用证据 ID" in prompt
    assert "gn:智能家居" in prompt
    assert "zt:2026-11-17:000521" in prompt


def test_verify_fake_evidence_unverified():
    stock = {
        "code": "000521",
        "tdx_concepts": [
            {
                "name": "智能家居",
                "kind": "GN",
                "member_count": 292,
                "concept_id": "GN:智能家居",
            },
        ],
        "zt_history": [{"date": "2026-11-17", "lbts": 2}],
    }
    catalog = tm.build_evidence_catalog(stock)
    parsed = {
        "primary_themes": [
            {
                "name": "虚构题材",
                "confidence": 0.9,
                "evidence_ids": ["gn:火星殖民", "zt:2099-01-01:999999"],
            }
        ],
        "secondary_themes": [],
    }
    out = tm.verify_ai_payload(parsed, catalog)
    assert out["verify_tier"] == "unverified"
    assert out["ai"]["primary_themes"][0]["verify_tier"] == "unverified"
    assert out["ai"]["primary_themes"][0]["invalid_ids"]


def test_verify_partial_and_verified():
    stock = {
        "code": "000521",
        "tdx_concepts": [
            {
                "name": "智能家居",
                "kind": "GN",
                "member_count": 292,
                "concept_id": "GN:智能家居",
            },
            {"name": "家电", "kind": "HY", "member_count": 80, "concept_id": "HY:家电"},
        ],
        "zt_history": [{"date": "2026-11-17", "lbts": 2}],
    }
    catalog = tm.build_evidence_catalog(stock)
    partial = tm.verify_ai_payload(
        {
            "primary_themes": [
                {"name": "A", "evidence_ids": ["gn:智能家居", "gn:不存在"]},
                {"name": "B", "evidence_ids": ["hy:家电"]},
            ]
        },
        catalog,
    )
    assert partial["verify_tier"] == "partial"

    ok = tm.verify_ai_payload(
        {
            "primary_themes": [
                {
                    "name": "智能家居",
                    "evidence_ids": ["gn:智能家居", "zt:2026-11-17:000521"],
                },
            ]
        },
        catalog,
    )
    assert ok["verify_tier"] == "verified"
    assert ok["evidence_snapshot_hash"]


def test_mine_themes_attaches_verify_tier(monkeypatch, tmp_path):
    payload = {
        "primary_themes": [
            {
                "name": "智能家居",
                "confidence": 0.9,
                "why": "TDX标签",
                "catalyst": "",
                "evidence_ids": ["gn:智能家居"],
            }
        ],
        "secondary_themes": [],
        "discarded_tdx_tags": ["含B股"],
        "narrative": "家电智能化主线",
        "crowd_risk": "中",
        "actionable_notes": ["关注连板晋级"],
        "vs_tdx": "强调智能家居",
    }

    def fake_chat(*_a, **_k):
        return json.dumps(payload, ensure_ascii=False)

    monkeypatch.setattr(tm, "chat_completion", fake_chat)
    monkeypatch.setenv("VIBE_THEME_MINE_EVIDENCE", "1")
    # 证据开关在调用时读取环境变量。
    stock = {
        "code": "000521",
        "name": "长虹美菱",
        "tdx_concepts": [
            {
                "name": "智能家居",
                "kind": "GN",
                "member_count": 292,
                "concept_id": "GN:智能家居",
            },
        ],
        "zt_history": [],
        "on_ladder": None,
    }
    out = tm.mine_themes(
        stock,
        model="test-model",
        base_url="https://example.com/v1",
        api_key="sk-test",
        runs_dir=str(tmp_path),
    )
    assert out["ai"]["narrative"] == "家电智能化主线"
    assert out["verify_tier"] == "verified"
    assert out["evidence"]["snapshot_hash"]
    assert out["path"]
    assert isinstance(out["path"], str)
    assert "theme_tiers" in out and out["theme_tiers"]["counts"]["l3"] >= 1
    assert "theme_lock" in out
    saved = json.loads(
        (tmp_path / f"theme_mine_{out['id']}.json").read_text(encoding="utf-8")
    )
    assert saved["verify_tier"] == "verified"
    assert "theme_tiers" in saved and "theme_lock" in saved
