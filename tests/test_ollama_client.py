import httpx
import pytest
from fakes import FakeOllama

from privatelab.config import Settings
from privatelab.ollama_client import OllamaClient, OllamaError, _drop_think, strip_thinking


def test_strip_thinking():
    assert strip_thinking("<think>hmm\nlong</think>\n\nHello") == "Hello"


def test_drop_think_across_chunks():
    state = False
    out = []
    for piece in ["Hi ", "<think>plan", " more", "</think> The", " answer <think>x</think>!"]:
        text, state = _drop_think(piece, state)
        out.append(text)
    assert "".join(out) == "Hi The answer !"
    assert state is False


def test_stream_never_yields_reasoning():
    fake = FakeOllama(
        chat=lambda p: {
            "content": "",
            "stream_parts": ["<think>secret", " plan</think>", "Hello", " there"],
        }
    )
    c = OllamaClient(Settings(), transport=fake.transport())
    assert "".join(c.chat_stream([{"role": "user", "content": "hi"}])) == "Hello there"


def test_nomic_gets_task_prefixes():
    fake = FakeOllama()
    c = OllamaClient(Settings(embed_model="nomic-embed-text"), transport=fake.transport())
    c.embed(["doc text"])
    c.embed(["question"], kind="query")
    inputs = [b["input"][0] for p, b in fake.calls if p == "/api/embed"]
    assert inputs == ["search_document: doc text", "search_query: question"]


def test_other_embedders_get_no_prefix():
    fake = FakeOllama()
    OllamaClient(Settings(embed_model="all-minilm"), transport=fake.transport()).embed(["x"])
    assert fake.calls[-1][1]["input"] == ["x"]


def test_running_reports_gpu_share():
    fake = FakeOllama(gpu=0.5)
    [m] = OllamaClient(Settings(), transport=fake.transport()).running()
    assert m["gpu_percent"] == 50 and m["size_gb"] == 6.0


def test_chat_metrics():
    fake = FakeOllama()
    r = OllamaClient(Settings(), transport=fake.transport()).chat(
        [{"role": "user", "content": "x"}]
    )
    assert r.tokens_per_second == 40.0 and r.output_tokens == 40


def test_unreachable_raises_clear_error():
    fake = FakeOllama()
    fake.down = True
    c = OllamaClient(Settings(), transport=fake.transport())
    with pytest.raises(OllamaError, match="not reachable"):
        c.models()
    with pytest.raises(OllamaError, match="not reachable"):
        c.embed(["x"])


def test_http_error_is_reported():
    t = httpx.MockTransport(
        lambda r: httpx.Response(404, json={"error": "model 'qwen3:8b' not found"})
    )
    with pytest.raises(OllamaError, match="not found"):
        OllamaClient(Settings(), transport=t).chat([{"role": "user", "content": "x"}])


def test_settings_from_env(monkeypatch, tmp_path):
    monkeypatch.setenv("LAB_CHAT_MODEL", "qwen3:4b")
    monkeypatch.setenv("LAB_OLLAMA_URL", "http://host.docker.internal:11434/")
    monkeypatch.setenv("LAB_THINK", "true")
    monkeypatch.setenv("LAB_DATA_DIR", str(tmp_path))
    s = Settings.from_env()
    assert s.chat_model == "qwen3:4b" and s.think is True
    assert s.ollama_url == "http://host.docker.internal:11434" and s.data_dir == tmp_path
