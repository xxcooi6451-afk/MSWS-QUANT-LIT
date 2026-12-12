from __future__ import annotations

import re
from typing import Any


class ASTNode:
    def __init__(self) -> None:
        pass


class BinaryOp(ASTNode):
    def __init__(self, left: ASTNode, op: str, right: ASTNode) -> None:
        self.left = left
        self.op = op
        self.right = right


class UnaryOp(ASTNode):
    def __init__(self, op: str, operand: ASTNode) -> None:
        self.op = op
        self.operand = operand


class FunctionCall(ASTNode):
    def __init__(self, name: str, args: list[ASTNode]) -> None:
        self.name = name
        self.args = args


class Identifier(ASTNode):
    def __init__(self, name: str) -> None:
        self.name = name


class Literal(ASTNode):
    def __init__(self, value: Any) -> None:
        self.value = value


class FactorDSLParser:
    def __init__(self) -> None:
        self.pos = 0
        self.tokens: list[tuple[str, str]] = []
        self.current_token: tuple[str, str] | None = None

    def tokenize(self, expression: str) -> list[tuple[str, str]]:
        token_spec = [
            ('NUMBER', r'\d+(\.\d*)?'),
            ('IDENTIFIER', r'[a-zA-Z_][a-zA-Z0-9_]*'),
            ('OPERATOR', r'[+\-*/%=<>!&|~^]'),
            ('LPAREN', r'\('),
            ('RPAREN', r'\)'),
            ('COMMA', r','),
            ('BRACKET_L', r'\['),
            ('BRACKET_R', r'\]'),
            ('DOT', r'\.'),
            ('SKIP', r'\s+'),
        ]
        tok_regex = '|'.join('(?P<{}>{})'.format(*pair) for pair in token_spec)
        self.tokens = []
        for mo in re.finditer(tok_regex, expression):
            kind = mo.lastgroup
            value = mo.group()
            if kind == 'SKIP' or kind is None:
                continue
            self.tokens.append((kind, value))
        return self.tokens

    def advance(self) -> None:
        self.pos += 1
        self.current_token = self.tokens[self.pos] if self.pos < len(self.tokens) else None

    def parse(self, expression: str) -> ASTNode:
        self.tokenize(expression)
        self.pos = 0
        self.current_token = self.tokens[0] if self.tokens else None
        return self.parse_expression()

    def parse_expression(self) -> ASTNode:
        return self.parse_comparison()

    def parse_comparison(self) -> ASTNode:
        node = self.parse_term()
        while self.current_token and self.current_token[0] == 'OPERATOR':
            op = self.current_token[1]
            if op in ('==', '!=', '<', '<=', '>', '>='):
                self.advance()
                right = self.parse_term()
                node = BinaryOp(node, op, right)
        return node

    def parse_term(self) -> ASTNode:
        node = self.parse_factor()
        while self.current_token and self.current_token[0] == 'OPERATOR':
            op = self.current_token[1]
            if op in ('*', '/', '%'):
                self.advance()
                right = self.parse_factor()
                if node is not None and right is not None:
                    node = BinaryOp(node, op, right)
        return node if node is not None else Literal("0")

    def parse_factor(self) -> ASTNode:
        token = self.current_token
        if token is None:
            return Literal("0")
        if token[0] == 'NUMBER':
            self.advance()
            return Literal(token[1])
        if token[0] == 'IDENTIFIER':
            name = token[1]
            self.advance()
            if self.current_token and self.current_token[0] == 'LPAREN':
                self.advance()  # consume '('
                args: list[ASTNode] = []
                if self.current_token and self.current_token[0] != 'RPAREN':
                    while True:
                        args.append(self.parse_expression())
                        if self.current_token and self.current_token[0] == 'COMMA':
                            self.advance()
                            continue
                        break
                if self.current_token and self.current_token[0] == 'RPAREN':
                    self.advance()
                return FunctionCall(name, args)
            if self.current_token and self.current_token[0] == 'BRACKET_L':
                self.advance()
                obj = token[1]
                self.advance()
                if self.current_token and self.current_token[0] == 'BRACKET_R':
                    self.advance()
                return Identifier(obj)
        if token[0] == 'LPAREN':
            self.advance()
            node = self.parse_expression()
            if self.current_token and self.current_token[0] == 'RPAREN':
                self.advance()
            return node if node is not None else Literal("0")
        if token[0] == 'OPERATOR' and token[1] in ('+', '-'):
            op = token[1]
            self.advance()
            operand = self.parse_factor()
            return UnaryOp(op, operand)
        return Literal("0")
