"""经典因子与统一基线评估入口的集成测试。"""

from quant.factors.alpha.baseline import evaluate_alpha_library, make_synthetic_panel


def test_classic_baseline_uses_real_compute_and_preserves_lineage():
    panel, forward_returns = make_synthetic_panel(n_dates=90, n_assets=8)

    result = evaluate_alpha_library(
        version="158",
        implementation="classic",
        factor_ids=["qlib158_ma5", "gtja191_001"],
        panel=panel,
        forward_returns=forward_returns,
        preprocess="",
    )

    assert result["id"].tolist() == ["qlib158_ma5", "gtja191_001"]
    assert result["implementation"].tolist() == ["vendored_compute"] * 2
    assert result["family"].tolist() == ["qlib158", "gtja191"]
    assert result["source"].str.len().gt(0).all()
    assert result["error"].isna().all()


def test_classic_baseline_rejects_unknown_factor_id():
    panel, forward_returns = make_synthetic_panel(n_dates=30, n_assets=4)

    try:
        evaluate_alpha_library(
            implementation="classic",
            factor_ids=["not_a_factor"],
            panel=panel,
            forward_returns=forward_returns,
        )
    except KeyError as exc:
        assert "not_a_factor" in str(exc)
    else:
        raise AssertionError("未知因子必须显式失败，不能静默生成空基线")
