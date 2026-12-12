"""DSL Package - Factor Expression DSL with Template System."""

from .enhanced_parser import (
    EnhancedDSLParser,
    FactorExpressionBuilder,
    ParseResult,
    build_expression,
    compile_expression,
    compile_factor,
    parse_expression,
    validate_safe_expression,
)
from .parser import (
    ASTNode,
    BinaryOp,
    FactorDSLParser,
    FunctionCall,
    Identifier,
    Literal,
    UnaryOp,
)
from .template_registry import (
    FactorTemplate,
    TemplateParameter,
    TemplateRegistry,
    get_default_registry,
    get_template,
    instantiate_template,
    list_templates,
    search_templates,
)

__all__ = [
    # Base parser
    "FactorDSLParser",
    "ASTNode",
    "BinaryOp",
    "UnaryOp",
    "FunctionCall",
    "Identifier",
    "Literal",
    # Template system
    "TemplateParameter",
    "FactorTemplate",
    "TemplateRegistry",
    "get_default_registry",
    "list_templates",
    "get_template",
    "instantiate_template",
    "search_templates",
    # Enhanced parser
    "EnhancedDSLParser",
    "FactorExpressionBuilder",
    "ParseResult",
    "parse_expression",
    "build_expression",
    "compile_factor",
    "compile_expression",
    "validate_safe_expression",
]
