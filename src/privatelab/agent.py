"""A small tool-calling agent: the model picks tools, the code runs them, within limits.

Tools are read-only by design. The loop is bounded (max_steps) and every step is logged,
so a run can be inspected afterwards.
"""

from __future__ import annotations

import ast
import json
import operator
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from .rag import Lab

AGENT_PROMPT = """You are a private assistant running fully offline on the user's own machine.
Use the tools when they help: search_documents for anything about the user's files,
calculate for arithmetic, current_time for dates and times. Never invent tool results.
When you cite a document, name the source file. Answer briefly."""

_OPS: dict[type, Callable[..., Any]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def safe_calculate(expression: str) -> float:
    """Evaluate +-*/ // % ** on numbers only. No names, calls or attributes."""
    if len(expression) > 200:
        raise ValueError("expression too long")

    def ev(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, int | float):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
            if isinstance(node.op, ast.Pow) and abs(ev(node.right)) > 100:
                raise ValueError("exponent too large")
            return _OPS[type(node.op)](ev(node.left), ev(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](ev(node.operand))
        raise ValueError("only numbers and + - * / // % ** are allowed")

    return ev(ast.parse(expression, mode="eval"))


TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "search_documents",
            "description": "Search the user's indexed private documents for matching passages.",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string", "description": "what to look for"}},
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculate",
            "description": "Evaluate an arithmetic expression, e.g. '48 * 0.18 + 12'.",
            "parameters": {
                "type": "object",
                "properties": {"expression": {"type": "string"}},
                "required": ["expression"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "current_time",
            "description": "Current date and time in an IANA time zone such as Asia/Singapore.",
            "parameters": {
                "type": "object",
                "properties": {"timezone": {"type": "string"}},
                "required": [],
            },
        },
    },
]


@dataclass
class Step:
    tool: str
    arguments: dict[str, Any]
    result: str


@dataclass
class AgentRun:
    answer: str
    steps: list[Step] = field(default_factory=list)
    stopped: str = "answered"  # or "max_steps"


class Agent:
    def __init__(
        self, lab: Lab, max_steps: int = 4, now: Callable[[ZoneInfo], datetime] | None = None
    ):
        self.lab = lab
        self.max_steps = max_steps
        self._now = now or (lambda tz: datetime.now(tz))

    def _run_tool(self, name: str, args: dict[str, Any]) -> str:
        try:
            if name == "search_documents":
                hits = self.lab.retrieve(str(args.get("query", "")))
                if not hits:
                    return "No matching passages in the user's documents."
                return self.lab.format_sources(hits)
            if name == "calculate":
                return str(safe_calculate(str(args.get("expression", ""))))
            if name == "current_time":
                tz = ZoneInfo(str(args.get("timezone") or "UTC"))
                return self._now(tz).strftime("%Y-%m-%d %H:%M %Z (%A)")
            return f"Unknown tool {name}."
        except (ValueError, SyntaxError, ZeroDivisionError, ZoneInfoNotFoundError) as e:
            return f"Tool error: {e}"

    def run(self, question: str) -> AgentRun:
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": AGENT_PROMPT},
            {"role": "user", "content": question},
        ]
        steps: list[Step] = []
        for _ in range(self.max_steps):
            res = self.lab.llm.chat(messages, tools=TOOLS, temperature=0.0)
            if not res.tool_calls:
                return AgentRun(res.content, steps)
            messages.append(
                {"role": "assistant", "content": res.content, "tool_calls": res.tool_calls}
            )
            for call in res.tool_calls:
                fn = call.get("function", {})
                name = fn.get("name", "")
                args = fn.get("arguments") or {}
                if isinstance(args, str):  # some models send JSON text
                    try:
                        args = json.loads(args)
                    except json.JSONDecodeError:
                        args = {}
                result = self._run_tool(name, args)
                steps.append(Step(name, args, result[:2000]))
                messages.append({"role": "tool", "tool_name": name, "content": result})
        final = self.lab.llm.chat(
            messages + [{"role": "user", "content": "Give your final answer now, without tools."}],
            temperature=0.0,
        )
        return AgentRun(final.content, steps, stopped="max_steps")
