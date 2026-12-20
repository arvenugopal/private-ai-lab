"""End to end against a real Ollama with real models. Runs in CI on a tiny model.

LAB_E2E=1 LAB_CHAT_MODEL=qwen3:0.6b pytest -m e2e
"""

import os

import pytest
from conftest import SAMPLES

from privatelab.agent import Agent
from privatelab.config import Settings
from privatelab.ollama_client import OllamaClient
from privatelab.rag import Lab
from privatelab.store import SQLiteStore

pytestmark = [
    pytest.mark.e2e,
    pytest.mark.skipif(os.environ.get("LAB_E2E") != "1", reason="needs LAB_E2E=1 and Ollama"),
]


@pytest.fixture(scope="module")
def live(tmp_path_factory):
    base = Settings.from_env()
    s = Settings(
        **{**base.__dict__, "data_dir": tmp_path_factory.mktemp("e2e")},
    )
    lab = Lab(s, OllamaClient(s), SQLiteStore(s.data_dir / "e2e.sqlite3"))
    lab.ingest_path(SAMPLES)
    return lab


def test_models_present(live):
    names = live.llm.models()
    for m in (live.s.chat_model, live.s.embed_model):
        assert any(n == m or n == f"{m}:latest" for n in names), names


def test_retrieval_finds_the_right_section(live):
    hits = live.retrieve("How long are prompts and model outputs kept?")
    assert hits, "nothing above min_score: recalibrate LAB_MIN_SCORE"
    assert hits[0].chunk.source == "harbourline-ai-usage-policy.md"
    assert hits[0].chunk.location == "Retention"


def test_unrelated_question_finds_nothing(live):
    assert live.retrieve("What is a good recipe for banana bread?") == []


def test_grounded_answer(live):
    ans = live.ask("How long are prompts and model outputs kept for audit?")
    assert ans.retrieved >= 1
    assert "30" in ans.answer, ans.answer


def test_streaming_chat(live):
    msgs = [{"role": "user", "content": "Reply with one word: ready"}]
    text = "".join(live.llm.chat_stream(msgs))
    assert text.strip() and "<think>" not in text


def test_agent_completes(live):
    run = Agent(live, max_steps=3).run("Use the calculate tool: what is 1800000 * 0.6?")
    assert run.answer or run.steps
