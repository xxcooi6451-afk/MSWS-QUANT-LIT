"""Behavior contracts for performance-budget route summaries."""

from deploy.perf_budget import summarize


def _row(path, ms, status=200, detail=None):
    row = {"path": path, "ms": ms, "status": status}
    if detail is not None:
        row["detail"] = detail
    return row


def test_upstream_server_errors_are_reported_separately():
    rows = [
        _row("/api/chat", 20, 500, {"error": "upstream timeout"}),
        _row("/api/chat", 20, 500, {"error": "ConnectionError"}),
        _row("/api/chat", 20, 500, {"error": "database unavailable"}),
        _row("/api/chat", 20, 200),
    ]

    summary = summarize(rows)["/api/chat"]

    assert summary["count"] == 4
    assert summary["err_count"] == 1
    assert summary["err_upstream_count"] == 2
    assert summary["err_rate"] == 0.25
    assert summary["err4xx_count"] == 0


def test_client_errors_are_observable_but_not_server_errors():
    rows = [
        _row("/api/a", 10, 401),
        _row("/api/a", 10, 404),
        _row("/api/a", 10, 500),
    ]

    summary = summarize(rows)["/api/a"]

    assert summary["err_count"] == 1
    assert summary["err4xx_count"] == 2
    assert summary["err4xx_rate"] == 2 / 3


def test_malformed_detail_does_not_count_as_upstream_error():
    rows = [_row("/api/a", 10, 500, "upstream")]

    summary = summarize(rows)["/api/a"]

    assert summary["err_upstream_count"] == 0
    assert summary["err_count"] == 1
