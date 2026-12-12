from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
STRATEGY = ROOT / "quant" / "backtest" / "strategy.py"
REGISTRY = ROOT / "quant" / "backtest" / "strategies" / "registry.py"


def test_strategy_layer_does_not_import_deploy_core():
    source = STRATEGY.read_text(encoding="utf-8")
    assert "deploy" not in source
    assert "sys.path.insert" not in source


def test_single_registry_is_used():
    source = STRATEGY.read_text(encoding="utf-8")
    assert "_P0_STRATEGIES" not in source
    assert "from .strategies.registry import" in source
    assert REGISTRY.exists()


def test_metadata_is_generated_from_registry():
    from quant.backtest.strategies.registry import STRATEGIES
    from quant.backtest.strategy import get_strategy_metadata

    metadata = get_strategy_metadata()
    assert set(metadata) == set(STRATEGIES)
