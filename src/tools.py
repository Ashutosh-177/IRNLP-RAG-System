"""
External tools the agent can invoke. Deliberately small and deterministic:
- calculator: arithmetic via a restricted AST evaluator (no eval()/exec()).
- date_diff: difference between two ISO dates, in days/years.

Each tool returns a plain string observation the agent feeds back into its
reasoning loop, and raises ToolError on invalid input so the agent can react
to a tool failure instead of crashing.
"""

import ast
import operator
from datetime import date

_ALLOWED_BINOPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.Mod: operator.mod,
}
_ALLOWED_UNARYOPS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


class ToolError(Exception):
    pass


def _eval_node(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _ALLOWED_BINOPS:
        return _ALLOWED_BINOPS[type(node.op)](_eval_node(node.left), _eval_node(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _ALLOWED_UNARYOPS:
        return _ALLOWED_UNARYOPS[type(node.op)](_eval_node(node.operand))
    raise ToolError(f"unsupported expression element: {ast.dump(node)}")


def calculator(expression: str) -> str:
    try:
        tree = ast.parse(expression, mode="eval")
        result = _eval_node(tree.body)
    except (SyntaxError, ToolError, ZeroDivisionError, TypeError) as e:
        raise ToolError(f"could not evaluate '{expression}': {e}")
    return f"{expression} = {result}"


def date_diff(date_a: str, date_b: str, unit: str = "years") -> str:
    try:
        a = date.fromisoformat(date_a)
        b = date.fromisoformat(date_b)
    except ValueError as e:
        raise ToolError(f"invalid ISO date(s) '{date_a}', '{date_b}': {e}")
    days = abs((b - a).days)
    if unit == "days":
        return f"difference between {date_a} and {date_b} = {days} days"
    years = days // 365
    return f"difference between {date_a} and {date_b} = approximately {years} years ({days} days)"


TOOLS = {
    "calculator": {
        "fn": calculator,
        "description": "Evaluate an arithmetic expression, e.g. '2024 - 1955'.",
        "parameters": {"expression": "string, a valid arithmetic expression"},
    },
    "date_diff": {
        "fn": date_diff,
        "description": "Compute the difference between two ISO (YYYY-MM-DD) dates.",
        "parameters": {"date_a": "string ISO date", "date_b": "string ISO date", "unit": "'years' or 'days', optional"},
    },
}
