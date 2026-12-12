from quant.factors.mining.gp_v2.templates.registry import (
    TemplateRegistry,
    create_default_templates,
)


def test_search_and_json_yaml_round_trips(tmp_path):
    registry = TemplateRegistry()
    template = create_default_templates()[0]

    assert registry.register(template)
    assert registry.search("momentum") == [template]

    json_path = tmp_path / "registry.json"
    yaml_path = tmp_path / "registry.yaml"
    registry.save_json(json_path)
    registry.save_yaml(yaml_path)

    json_restored = TemplateRegistry()
    json_restored.load_json(json_path)
    yaml_restored = TemplateRegistry()
    yaml_restored.load_yaml(yaml_path)

    assert json_restored.get("momentum").expression == template.expression
    assert yaml_restored.get("momentum").expression == template.expression
