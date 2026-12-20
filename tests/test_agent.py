from datetime import datetime

import pytest
from conftest import SAMPLES

from privatelab.agent import Agent, safe_calculate


@pytest.mark.parametrize(
    "expr,expected", [("2+3*4", 14), ("(1800000*0.6)", 1080000), ("-2**3", -8), ("7//2", 3)]
)
def test_calculator(expr, expected):
    assert safe_calculate(expr) == expected


@pytest.mark.parametrize("expr", ["__import__('os')", "a+1", "2**1000", "open('x')", "x" * 300])
def test_calculator_rejects_code(expr):
    with pytest.raises((ValueError, SyntaxError)):
        safe_calculate(expr)


def _scripted(*turns):
    it = iter(turns)
    return lambda payload: next(it)


def test_agent_uses_tools_then_answers(lab, fake):
    lab.ingest_path(SAMPLES)
    fake.chat_fn = _scripted(
        {
            "content": "",
            "tool_calls": [
                {
                    "function": {
                        "name": "search_documents",
                        "arguments": {"query": "capital budget tranches"},
                    }
                },
                {"function": {"name": "calculate", "arguments": '{"expression": "1800000*0.6"}'}},
            ],
        },
        {"content": "Q1 2027 releases SGD 1,080,000 (harbourline-gpu-capacity-plan.md)."},
    )
    run = Agent(lab).run("How much of the capital budget arrives in Q1 2027?")
    assert run.stopped == "answered"
    assert [s.tool for s in run.steps] == ["search_documents", "calculate"]
    assert "capacity-plan" in run.steps[0].result
    assert run.steps[1].result == "1080000.0"
    # tool results were fed back to the model with the tool name
    last = [b for p, b in fake.calls if p == "/api/chat"][-1]
    assert [m["role"] for m in last["messages"]][-2:] == ["tool", "tool"]
    assert last["tools"]


def test_agent_time_tool_and_bad_timezone(lab, fake):
    fixed = lambda tz: datetime(2026, 12, 20, 9, 30, tzinfo=tz)  # noqa: E731
    fake.chat_fn = _scripted(
        {
            "content": "",
            "tool_calls": [
                {"function": {"name": "current_time", "arguments": {"timezone": "Asia/Singapore"}}},
                {"function": {"name": "current_time", "arguments": {"timezone": "Mars/Base"}}},
                {"function": {"name": "rm_rf", "arguments": {}}},
            ],
        },
        {"content": "It is 09:30 in Singapore."},
    )
    run = Agent(lab, now=fixed).run("What time is it in Singapore?")
    assert run.steps[0].result.startswith("2026-12-20 09:30")
    assert run.steps[1].result.startswith("Tool error")
    assert run.steps[2].result == "Unknown tool rm_rf."


def test_agent_stops_at_max_steps(lab, fake):
    loop = {
        "content": "",
        "tool_calls": [{"function": {"name": "calculate", "arguments": {"expression": "1+1"}}}],
    }
    calls = {"n": 0}

    def chat(payload):
        calls["n"] += 1
        return loop if payload.get("tools") else {"content": "Final: 2"}

    fake.chat_fn = chat
    run = Agent(lab, max_steps=3).run("loop forever")
    assert run.stopped == "max_steps" and run.answer == "Final: 2"
    assert len(run.steps) == 3 and calls["n"] == 4
