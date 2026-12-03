"""A bounded arithmetic tool for the local agent."""

import ast
import math
import operator

_OPERATIONS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


def calculate(expression: str) -> float:
    if len(expression) > 120:
        raise ValueError("Expression too long")
    try:
        root = ast.parse(expression.strip(), mode="eval")
        if sum(1 for _ in ast.walk(root)) > 40:
            raise ValueError("Expression too complex")

        def resolve(node):
            if isinstance(node, ast.Constant) and type(node.value) in {int, float}:
                value = float(node.value)
            elif isinstance(node, ast.BinOp) and type(node.op) in _OPERATIONS:
                value = _OPERATIONS[type(node.op)](
                    resolve(node.left), resolve(node.right)
                )
            elif isinstance(node, ast.UnaryOp) and type(node.op) in _OPERATIONS:
                value = _OPERATIONS[type(node.op)](resolve(node.operand))
            else:
                raise ValueError("Unsupported calculator syntax")
            if not math.isfinite(value) or abs(value) > 1e12:
                raise ValueError("Calculator value out of range")
            return value

        return resolve(root.body)
    except (SyntaxError, ZeroDivisionError, OverflowError) as exc:
        raise ValueError("Invalid arithmetic expression") from exc
