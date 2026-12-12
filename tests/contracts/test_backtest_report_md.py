"""P3-4 契约：generate_backtest_markdown 从 run 记录生成 Markdown。"""
from quant.backtest.report import generate_backtest_markdown


def _run():
    return {
        "id": "20260911170222_a8ae92",
        "symbol": "sh600519",
        "start": "2018-01-01",
        "end": "2018-12-31",
        "strategy": "双均线",
        "engine_version": "next_open",
        "params": {"short": 20, "long": 60},
        "cash": 100000.0,
        "metrics": {"total_return": -31.07, "annual_return": -31.17,
                    "max_drawdown": 40.64, "sharpe": -1.34,
                    "win_rate": 7.0, "days": 243,
                    "final_value": 68934.48, "benchmark_return": -25.52},
        "nav": [{"date": "2018-01-02", "value": 100000.0},
                {"date": "2018-01-03", "value": 99500.0},
                {"date": "2018-12-28", "value": 68934.48}],
        "trades": [{"date": "2018-05-28", "side": "buy", "price": 433.636,
                    "shares": 200, "fee": 26.02}],
        "created": "2026-09-11T17:02:22",
    }


def test_contains_meta_and_metrics():
    md = generate_backtest_markdown(_run())
    assert "20260911170222_a8ae92" in md
    assert "sh600519" in md
    assert "双均线" in md
    assert "-31.07" in md
    assert md.startswith("#")


def test_nav_and_trades_sections():
    md = generate_backtest_markdown(_run())
    assert "## 净值" in md
    assert "100000.0" in md and "68934.48" in md
    assert "## 交易" in md
    assert "2018-05-28" in md and "buy" in md


def test_xss_sanitized():
    run = _run()
    run["symbol"] = "<script>alert(1)</script>"
    run["strategy"] = 'x"`<>'
    md = generate_backtest_markdown(run)
    assert "<script>" not in md
    assert '"`<' not in md


def test_empty_run_no_crash():
    md = generate_backtest_markdown({})
    assert "## 净值" in md and "## 交易" in md


# ── 裁判（UMP）小节 ────────────────────────────────────────────────────────

def _referee_run():
    run = _run()
    run.update({
        "ump_enabled": True,
        "ump_rejected": [
            {"date": "2018-05-29", "security_id": "sh600519",
             "plugin": "ump_main", "reason": "edge:vol_20=0.0600 > 0.0500"},
        ],
        "ump_impact": {
            "with": {"total_return": 12.0, "sharpe": 1.1, "max_drawdown": 8.0},
            "without": {"total_return": 4.0, "sharpe": 0.6,
                        "max_drawdown": 12.0},
            "blocked": 1,
        },
        "ump_model": {
            "registered": True, "path": "data/ump/demo-ump.json",
            "name": "demo-ump", "kind": "main", "mode": "any",
            "proven": True, "improved": True, "train_size": 280,
            "test_size": 120, "pnl_delta": 9000.0, "block_precision": 1.0,
            "digest": "5eb74889d15fd27c9d6254c8bcda81c90c3130699b60f658a5aae",
        },
    })
    return run


def test_referee_section_reports_when_not_enabled():
    md = generate_backtest_markdown(_run())
    assert "## 裁判（UMP）" in md
    assert "未启用" in md


def test_referee_section_renders_before_and_after():
    md = generate_backtest_markdown(_referee_run())

    assert "## 裁判（UMP）" in md
    assert "已启用" in md and "拦截 1 笔买入信号" in md
    assert "| 总收益(%) | 4.00 | 12.00 | +8.00 |" in md
    assert "| 夏普 | 0.60 | 1.10 | +0.50 |" in md
    assert "| 最大回撤(%) | 12.00 | 8.00 | -4.00 |" in md
    # 报告层会过滤 `>` 之类字符（防注入），所以只断言保留下来的部分
    assert "edge:vol_20=0.0600" in md


def test_referee_section_shows_the_certified_model():
    md = generate_backtest_markdown(_referee_run())

    assert "模型：demo-ump（main·any） · 已认证" in md
    assert "训练 280 / 测试 120" in md
    assert "样本外 pnl_delta +9000.00" in md
    assert "指纹 5eb74889d15f" in md


def test_referee_section_flags_an_unregistered_model():
    run = _referee_run()
    run["ump_model"] = {"registered": False, "path": "data/ump/adhoc.json"}

    md = generate_backtest_markdown(run)

    assert "未登记" in md
    assert "data/ump/adhoc.json" in md


def test_referee_section_survives_missing_impact():
    """只有拦截明细、没有对照指标时也要出小节（旧记录/单跑场景）。"""
    run = _referee_run()
    run.pop("ump_impact")

    md = generate_backtest_markdown(run)

    assert "拦截 1 笔买入信号" in md
    assert "变化" not in md


def test_referee_reason_is_sanitized():
    run = _referee_run()
    run["ump_rejected"][0]["reason"] = "<script>alert(1)</script>"

    md = generate_backtest_markdown(run)

    assert "<script>" not in md
