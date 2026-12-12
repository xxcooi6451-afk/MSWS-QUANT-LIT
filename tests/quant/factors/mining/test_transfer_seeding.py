from quant.factors.mining.gp_v2.initialization.heuristic_seeding import ExpressionTree
from quant.factors.mining.gp_v2.initialization.transfer_seeding import (
    FactorKnowledgeBase,
    TransferConfig,
    TransferLearningSeeder,
)


def test_knowledge_base_round_trip_and_target_data_compatibility(tmp_path):
    config = TransferConfig(cache_dir=str(tmp_path))
    knowledge = FactorKnowledgeBase(config)
    knowledge.add_factor(ExpressionTree(value=1.0), {"icir": 1.0}, {})
    knowledge.save("source")

    restored = FactorKnowledgeBase(config)
    assert restored.load("source")
    assert len(restored.factors) == 1
    assert restored.factor_metadata[0]["fitness"] == {"icir": 1.0}

    seeder = TransferLearningSeeder(config)
    seeder.kb = restored
    assert len(seeder.seed_from_knowledge(1, target_data={"unused": True})) == 1
