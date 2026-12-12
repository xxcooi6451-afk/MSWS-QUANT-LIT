from quant.services.advanced_mining.expression_tree import (
    ExpressionValidationError,
    ExprNode,
    NodeType,
    parse_expression,
    validate_and_detect,
    validate_expression,
)


class TestBasic:
    def test_parse_simple(self):
        node = parse_expression("close")
        assert node.node_type == NodeType.FEATURE
        assert node.value == "close"
    def test_parse_function(self):
        node = parse_expression("ts_mean(close, 20)")
        assert node.node_type == NodeType.FUNCTION
        assert node.value == "ts_mean"
        assert node.window == 20
    def test_lookahead(self):
        node, issues = validate_and_detect("ts_mean(future_close, 20)")
        assert len(issues) >= 1
        assert "future data" in issues[0]
    def test_validation_error(self):
        node = ExprNode(NodeType.FUNCTION, "ts_mean", (ExprNode(NodeType.FEATURE, "close"),), window=None)
        try:
            validate_expression(node)
            raise AssertionError()
        except ExpressionValidationError:
            pass
