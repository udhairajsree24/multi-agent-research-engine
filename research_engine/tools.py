"""Tool registry and built-in tools.

Tools are plain callables registered by name with a JSON-schema-ish
description, so an LLM backend (or the offline mock brain) can pick
them the same way it would with a hosted function-calling API.
"""
from __future__ import annotations

import ast
import math
import os
import re
import signal
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict[str, str]
    fn: Callable[..., Any]

    def schema(self) -> dict:
        return {"name": self.name, "description": self.description,
                "parameters": self.parameters}


@dataclass
class ToolResult:
    tool: str
    ok: bool
    output: Any = None
    error: str | None = None

    def as_text(self) -> str:
        if self.ok:
            return str(self.output)
        return f"ERROR from {self.tool}: {self.error}"


class ToolRegistry:
    """Name -> Tool map with safe dispatch (errors become observations)."""

    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> Tool:
        self._tools[tool.name] = tool
        return tool

    def names(self) -> list[str]:
        return sorted(self._tools)

    def schemas(self) -> list[dict]:
        return [self._tools[n].schema() for n in self.names()]

    def dispatch(self, name: str, args: dict | None = None) -> ToolResult:
        tool = self._tools.get(name)
        if tool is None:
            return ToolResult(name, False,
                              error=f"unknown tool '{name}'; available: {self.names()}")
        try:
            return ToolResult(name, True, output=tool.fn(**(args or {})))
        except Exception as exc:  # tool failure is an observation, not a crash
            return ToolResult(name, False, error=f"{type(exc).__name__}: {exc}")


# ---------------------------------------------------------------- calculator
_SAFE_FUNCS = {"sqrt": math.sqrt, "abs": abs, "round": round, "min": min,
               "max": max, "log": math.log, "exp": math.exp, "pi": math.pi,
               "e": math.e}
_SAFE_OPS = (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod,
             ast.Pow, ast.USub, ast.UAdd)


def _eval_expr(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _eval_expr(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.BinOp) and isinstance(node.op, _SAFE_OPS):
        left, right = _eval_expr(node.left), _eval_expr(node.right)
        op = node.op
        if isinstance(op, ast.Add): return left + right
        if isinstance(op, ast.Sub): return left - right
        if isinstance(op, ast.Mult): return left * right
        if isinstance(op, ast.Div): return left / right
        if isinstance(op, ast.FloorDiv): return left // right
        if isinstance(op, ast.Mod): return left % right
        if isinstance(op, ast.Pow):
            if abs(right) > 1000:
                raise ValueError("exponent too large")
            return left ** right
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        val = _eval_expr(node.operand)
        return -val if isinstance(node.op, ast.USub) else val
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) \
            and node.func.id in _SAFE_FUNCS and not node.keywords:
        return float(_SAFE_FUNCS[node.func.id](*[_eval_expr(a) for a in node.args]))
    if isinstance(node, ast.Name) and node.id in ("pi", "e"):
        return float(_SAFE_FUNCS[node.id])
    raise ValueError(f"disallowed expression element: {type(node).__name__}")


def calculator(expression: str) -> float:
    """Evaluate an arithmetic expression via a whitelisted AST walk."""
    tree = ast.parse(expression, mode="eval")
    result = _eval_expr(tree)
    return int(result) if float(result).is_integer() else round(result, 10)


# --------------------------------------------------------------- doc search
@dataclass
class DocSearch:
    """Keyword search over a local folder of .md/.txt files (offline
    stand-in for a web-search / RAG retrieval tool)."""
    root: Path
    _docs: list[tuple[str, str]] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.root = Path(self.root)
        if self.root.is_dir():
            for path in sorted(self.root.rglob("*")):
                if path.suffix.lower() in (".md", ".txt") and path.is_file():
                    self._docs.append((path.name,
                                        path.read_text(errors="replace")))

    def __call__(self, query: str, top_k: int = 3) -> str:
        terms = [t for t in re.findall(r"[a-z0-9]+", query.lower())
                 if len(t) > 2]
        scored = []
        for name, text in self._docs:
            low = text.lower()
            score = sum(low.count(t) for t in terms)
            if score:
                # best snippet: non-heading line with most query-term hits
                lines = [ln for ln in text.splitlines()
                         if ln.strip() and not ln.lstrip().startswith("#")]
                best = max(lines or [""],
                           key=lambda ln: sum(t in ln.lower() for t in terms))
                scored.append((score, name, best.strip()))
        scored.sort(reverse=True)
        if not scored:
            return f"No documents matched '{query}'."
        return "\n".join(f"[{name}] {snippet}"
                         for _, name, snippet in scored[:top_k])


# --------------------------------------------------------------- file reader
@dataclass
class FileReader:
    """Read text files, sandboxed to a root directory."""
    root: Path
    max_chars: int = 8000

    def __call__(self, path: str) -> str:
        root = Path(self.root).resolve()
        target = (root / path).resolve()
        if root not in target.parents and target != root:
            raise PermissionError(f"path escapes sandbox root: {path}")
        text = target.read_text(errors="replace")
        return text[: self.max_chars]


# ------------------------------------------------------------- code executor
class _Timeout(Exception):
    pass


def _alarm(signum, frame):  # pragma: no cover - signal path
    raise _Timeout("code execution timed out")


_FORBIDDEN_NODES = (ast.Import, ast.ImportFrom, ast.Global, ast.Nonlocal)
_FORBIDDEN_NAMES = {"open", "eval", "exec", "compile", "input", "__import__",
                    "globals", "locals", "vars", "getattr", "setattr",
                    "delattr", "breakpoint", "help", "memoryview"}


def code_exec(code: str, timeout_s: float = 2.0) -> str:
    """Sandbox-lite Python execution.

    AST whitelist (no imports, no dunder access, no dangerous builtins),
    a tiny builtin set, a wall-clock timeout, and capped output.
    This is a demo-grade sandbox, not a security boundary for hostile
    code -- see README.
    """
    tree = ast.parse(code, mode="exec")
    for node in ast.walk(tree):
        if isinstance(node, _FORBIDDEN_NODES):
            raise PermissionError(f"forbidden statement: {type(node).__name__}")
        if isinstance(node, ast.Attribute) and node.attr.startswith("_"):
            raise PermissionError(f"forbidden attribute: {node.attr}")
        if isinstance(node, ast.Name) and node.id in _FORBIDDEN_NAMES:
            raise PermissionError(f"forbidden name: {node.id}")

    printed: list[str] = []
    safe_builtins = {
        "print": lambda *a: printed.append(" ".join(str(x) for x in a)),
        "len": len, "range": range, "sum": sum, "min": min, "max": max,
        "abs": abs, "round": round, "sorted": sorted, "enumerate": enumerate,
        "zip": zip, "list": list, "dict": dict, "set": set, "tuple": tuple,
        "str": str, "int": int, "float": float, "bool": bool,
    }
    namespace: dict[str, Any] = {"__builtins__": safe_builtins}
    old_handler = signal.signal(signal.SIGALRM, _alarm)
    signal.setitimer(signal.ITIMER_REAL, timeout_s)
    try:
        exec(compile(tree, "<agent-code>", "exec"), namespace)  # noqa: S102
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old_handler)
    out = "\n".join(printed)
    result = namespace.get("result")
    if result is not None:
        out = (out + f"\nresult = {result}").strip()
    return out[:4000] or "(no output)"


def default_registry(docs_root: str | Path = "sample_docs",
                     files_root: str | Path = ".") -> ToolRegistry:
    registry = ToolRegistry()
    registry.register(Tool(
        "calculator", "Evaluate an arithmetic expression, e.g. '0.17*2340+sqrt(144)'",
        {"expression": "string"}, calculator))
    registry.register(Tool(
        "doc_search", "Search local documents for relevant passages with citations",
        {"query": "string", "top_k": "int (optional)"}, DocSearch(Path(docs_root))))
    registry.register(Tool(
        "file_reader", "Read a text file inside the sandbox root",
        {"path": "string"}, FileReader(Path(files_root))))
    registry.register(Tool(
        "code_exec", "Run a short Python snippet in a sandbox; print() or set `result`",
        {"code": "string"}, code_exec))
    return registry
