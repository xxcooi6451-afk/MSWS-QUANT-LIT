"""Contract tests for app-server hotspot score normalization."""

from deploy.app_server import _hotspot_scores


def _summary():
    return {
        "rare_leaders": [
            {"code": "600519", "score": 2.0},
            {"stock_code": "600519", "score": 3.5},
            {"code": "000001", "score": "invalid"},
            {"code": "", "score": 9.0},
            "invalid-item",
        ],
        "concept_leaders": [
            {
                "top_stocks": [
                    {"code": "000002", "net_inflow": 7.5},
                    {"code": "600519", "net_inflow": -1.0},
                    {"code": "", "net_inflow": 9.0},
                    "invalid-item",
                ]
            },
            "invalid-item",
        ],
    }


def test_hotspot_scores_maps_and_deduplicates_both_categories(monkeypatch):
    import deploy.app_server as app_server

    monkeypatch.setattr(
        app_server.hotspot_analyzer,
        "get_hotspot_summary_api",
        lambda top_n: _summary(),
    )

    scores = _hotspot_scores(top_n=5)

    assert scores == {
        "sh600519": 3.5,
        "sz000001": 1.0,
        "sz000002": 7.5,
    }


def test_hotspot_scores_filters_requested_categories(monkeypatch):
    import deploy.app_server as app_server

    monkeypatch.setattr(
        app_server.hotspot_analyzer,
        "get_hotspot_summary_api",
        lambda top_n: _summary(),
    )

    assert _hotspot_scores(categories=["concept_leaders"], top_n=1) == {
        "sh600519": -1.0,
        "sz000002": 7.5,
    }
    assert _hotspot_scores(categories=["rare_leaders"], top_n=1) == {
        "sh600519": 3.5,
        "sz000001": 1.0,
    }


def test_hotspot_scores_summary_failure_returns_empty(monkeypatch):
    import deploy.app_server as app_server

    def fail(top_n):
        raise RuntimeError("summary unavailable")

    monkeypatch.setattr(
        app_server.hotspot_analyzer,
        "get_hotspot_summary_api",
        fail,
    )

    assert _hotspot_scores() == {}
