"""Small allow-listed reusable tools for the agent layer.

No shell, no network, no arbitrary file access. Tools are deterministic and easy to test.
"""

from __future__ import annotations

import ast
import io
import json
import math
import re
from collections.abc import Callable
from contextlib import redirect_stdout
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ALLOWED_BINARY = {
    ast.Add: lambda a, b: a + b,
    ast.Sub: lambda a, b: a - b,
    ast.Mult: lambda a, b: a * b,
    ast.Div: lambda a, b: a / b,
    ast.FloorDiv: lambda a, b: a // b,
    ast.Mod: lambda a, b: a % b,
    ast.Pow: lambda a, b: a**b,
}
ALLOWED_UNARY = {ast.UAdd: lambda a: +a, ast.USub: lambda a: -a}
ALLOWED_FUNCS: dict[str, Callable[..., Any]] = {
    "abs": abs,
    "round": round,
    "min": min,
    "max": max,
    "sqrt": math.sqrt,
}


class ToolError(ValueError):
    pass


def safe_calculate(expression: str) -> float:
    """Evaluate a small arithmetic expression without eval()."""
    if not isinstance(expression, str) or len(expression) > 300:
        raise ToolError("expression must be a string under 300 characters")
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError as exc:
        raise ToolError(f"invalid expression: {exc.msg}") from exc
    if sum(1 for _ in ast.walk(tree)) > 100:
        raise ToolError("expression is too complex")

    def visit(node: ast.AST) -> Any:
        if isinstance(node, ast.Expression):
            return visit(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return node.value
        if isinstance(node, ast.UnaryOp) and type(node.op) in ALLOWED_UNARY:
            return ALLOWED_UNARY[type(node.op)](visit(node.operand))
        if isinstance(node, ast.BinOp) and type(node.op) in ALLOWED_BINARY:
            left, right = visit(node.left), visit(node.right)
            if isinstance(node.op, ast.Pow) and (abs(right) > 100 or abs(left) > 1e6):
                raise ToolError("exponent is too large")
            value = ALLOWED_BINARY[type(node.op)](left, right)
            if not isinstance(value, (int, float)) or not math.isfinite(float(value)):
                raise ToolError("result is not a finite number")
            return value
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in ALLOWED_FUNCS and not node.keywords:
            args = [visit(arg) for arg in node.args]
            if len(args) > 5:
                raise ToolError("too many arguments")
            return ALLOWED_FUNCS[node.func.id](*args)
        raise ToolError(f"disallowed expression element: {type(node).__name__}")

    result = visit(tree)
    if not isinstance(result, (int, float)) or not math.isfinite(float(result)):
        raise ToolError("result is not a finite number")
    return float(result)


@dataclass
class ToolSpec:
    name: str
    description: str
    parameters: dict[str, Any]
    handler: Callable[[dict[str, Any]], Any]


class ToolRegistry:
    def __init__(self) -> None:
        self.tools: dict[str, ToolSpec] = {}

    def register(self, spec: ToolSpec) -> None:
        self.tools[spec.name] = spec

    def names(self) -> list[str]:
        return sorted(self.tools)

    def describe(self, allowed: list[str] | None = None) -> list[dict[str, Any]]:
        names = self.names() if allowed is None else [name for name in allowed if name in self.tools]
        return [
            {"name": self.tools[name].name, "description": self.tools[name].description, "parameters": self.tools[name].parameters}
            for name in names
        ]

    def execute(self, name: str, arguments: dict[str, Any]) -> Any:
        if name not in self.tools:
            raise ToolError(f"tool {name!r} is not allowed")
        try:
            return self.tools[name].handler(arguments)
        except ToolError:
            raise
        except Exception as exc:  # defensive boundary around a tool
            raise ToolError(f"tool {name!r} failed: {type(exc).__name__}: {exc}") from exc


def _policy_handler(policies: list[dict[str, str]]):
    def handler(arguments: dict[str, Any]) -> dict[str, Any]:
        query = str(arguments.get("query", "")).strip()
        if not query:
            raise ToolError("query is required")
        words = {word for word in re.findall(r"[a-z0-9]+", query.lower()) if len(word) > 2}
        scored = []
        for policy in policies:
            text = policy["text"] + " " + policy["topic"] + " " + policy["title"]
            tokens = set(re.findall(r"[a-z0-9]+", text.lower()))
            score = len(words & tokens)
            scored.append((score, policy))
        scored.sort(key=lambda pair: pair[0], reverse=True)
        matches = [
            {"topic": policy["topic"], "title": policy["title"], "policy": policy["text"], "score": score}
            for score, policy in scored[:3]
            if score > 0
        ]
        if not matches:
            matches = [{"topic": p["topic"], "title": p["title"], "policy": p["text"], "score": 0} for p in policies[:2]]
        return {"query": query, "matches": matches}

    return handler


def default_tools(policies_path: Path | None = None, knowledge_path: Path | None = None, sandbox=None) -> ToolRegistry:
    registry = ToolRegistry()
    registry.register(
        ToolSpec(
            name="calculator",
            description="Evaluate a basic arithmetic expression. Use for exact numeric calculations.",
            parameters={"type": "object", "properties": {"expression": {"type": "string"}}, "required": ["expression"]},
            handler=lambda args: {"expression": args.get("expression", ""), "value": safe_calculate(str(args.get("expression", "")))},
        )
    )
    registry.register(
        ToolSpec(
            name="python_snippet",
            description="Safely run a small deterministic Python snippet (assignments, for/if, functions, print, range, len, sum, basic strings/lists). Use for any Python code-tracing task.",
            parameters={"type": "object", "properties": {"code": {"type": "string"}}, "required": ["code"]},
            handler=lambda args: safe_python_snippet(str(args.get("code", ""))),
        )
    )
    if policies_path is None:
        policies_path = Path(__file__).resolve().parents[3] / "configs" / "support_policies.json"
    policies = json.loads(Path(policies_path).read_text(encoding="utf-8"))["policies"]
    registry.register(
        ToolSpec(
            name="policy_lookup",
            description="Look up approved support policy snippets by topic or keywords. Use before drafting a customer reply.",
            parameters={"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]},
            handler=_policy_handler(policies),
        )
    )
    try:
        from .knowledge import KnowledgeBase

        knowledge_base = KnowledgeBase.from_jsonl(knowledge_path)
        registry.register(
            ToolSpec(
                name="knowledge_search",
                description="Search the local Wikipedia knowledge base for factual or encyclopedic evidence. Use before answering knowledge questions.",
                parameters={"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]},
                handler=lambda args: {"query": args.get("query", ""), "results": knowledge_base.search_documents(str(args.get("query", "")), min(5, max(1, int(args.get("k", 3)))))}
            )
        )
    except FileNotFoundError:
        # RAG tool is optional if the knowledge base snapshot is not present.
        pass
    try:
        if sandbox is None:
            from .sandbox import DockerCodeSandbox
            sandbox = DockerCodeSandbox(image="gateway-sandbox:py312")
        if sandbox.available():
            registry.register(
                ToolSpec(
                    name="docker_python",
                    description="Run untrusted model-written Python in an isolated Docker sandbox (network none, read-only inputs, CPU/memory/time limits). Use for general Python analysis beyond the tiny deterministic python_snippet.",
                    parameters={"type": "object", "properties": {"code": {"type": "string"}, "csv": {"type": "string"}}, "required": ["code"]},
                    handler=lambda args: sandbox.run(str(args.get("code", "")), str(args.get("csv", ""))),
                )
            )
    except Exception:
        # Sandbox is optional; if Docker/image/availability fails the safe python_snippet remains.
        pass
    return registry


_PYTHON_ALLOWED_NODES = {
    "Module", "Assign", "AugAssign", "For", "If", "Expr", "FunctionDef", "Return", "Call", "Name",
    "Load", "Store", "Constant", "List", "Tuple", "BinOp", "Add", "Sub", "Mult", "Div", "FloorDiv",
    "Mod", "Pow", "UnaryOp", "UAdd", "USub", "Not", "Compare", "Eq", "NotEq", "Lt", "LtE", "Gt",
    "GtE", "In", "NotIn", "BoolOp", "And", "Or", "Subscript", "Slice", "GeneratorExp",
    "comprehension", "arguments", "arg", "ListComp", "IfExp", "Dict", "Set", "JoinedStr",
    "FormattedValue", "Starred",
}


def safe_python_snippet(code: str) -> dict[str, Any]:
    """Run a tiny deterministic Python subset for code-tracing verification.

    This is NOT a general-purpose sandbox: it accepts only a small AST whitelist with no
    imports, attribute access, classes, lambdas, while loops or file/network access.
    """
    if not isinstance(code, str) or not code.strip() or len(code) > 3000:
        raise ToolError("code must be a non-empty string under 3000 characters")
    try:
        tree = ast.parse(code)
    except SyntaxError as original_exc:
        # Some models double-escape quotes/newlines inside JSON tool arguments.
        # If decoding one JSON-style escape layer produces valid Python, use it.
        try:
            decoded = bytes(code, "utf-8").decode("unicode_escape")
            tree = ast.parse(decoded)
            code = decoded
        except (SyntaxError, UnicodeDecodeError, ValueError):
            raise ToolError(f"invalid Python snippet: {original_exc.msg}") from original_exc
    for node in ast.walk(tree):
        if type(node).__name__ not in _PYTHON_ALLOWED_NODES:
            raise ToolError(f"disallowed Python construct: {type(node).__name__}")
        if isinstance(node, ast.Name) and node.id.startswith("_"):
            raise ToolError("private names are not allowed")
        if isinstance(node, ast.Call) and not isinstance(node.func, ast.Name):
            raise ToolError("only direct function calls are allowed")
    def limited_range(*args: Any) -> range:
        value = range(*args)
        if len(value) > 10000:
            raise ToolError("range is too large")
        return value
    safe_builtins = {
        "print": print, "len": len, "range": limited_range, "sum": sum, "min": min, "max": max,
        "abs": abs, "round": round, "str": str, "int": int, "float": float,
    }
    output = io.StringIO()
    try:
        with redirect_stdout(output):
            exec(compile(tree, "<agent-python-snippet>", "exec"), {"__builtins__": safe_builtins}, {})
    except ToolError:
        raise
    except Exception as exc:
        raise ToolError(f"Python snippet raised {type(exc).__name__}: {exc}") from exc
    text = output.getvalue()
    if len(text) > 10000:
        raise ToolError("output is too large")
    return {"stdout": text.rstrip("\n"), "lines": text.rstrip("\n").splitlines()}
