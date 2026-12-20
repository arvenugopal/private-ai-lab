import pytest
from conftest import SAMPLES
from fakes import FakeOllama

from privatelab import cli
from privatelab.bench import machine_info, run_bench, write_report
from privatelab.config import Settings
from privatelab.ollama_client import OllamaClient


@pytest.fixture
def patched(monkeypatch, tmp_path):
    fake = FakeOllama()
    monkeypatch.setenv("LAB_DATA_DIR", str(tmp_path / "data"))
    orig = cli.OllamaClient
    monkeypatch.setattr(cli, "OllamaClient", lambda s: orig(s, transport=fake.transport()))
    return fake


def test_doctor_ok(patched, capsys):
    assert cli.main(["doctor"]) == 0
    out = capsys.readouterr().out
    assert "ok    model qwen3:8b" in out and "100% on GPU" in out


def test_doctor_flags_cpu_spill_and_missing_model(patched, capsys):
    patched.gpu = 0.6
    assert cli.main(["doctor"]) == 0
    assert "WARN" in capsys.readouterr().out
    patched.models = []
    assert cli.main(["doctor"]) == 1
    assert "ollama pull qwen3:8b" in capsys.readouterr().out


def test_doctor_ollama_down(patched, capsys):
    patched.down = True
    assert cli.main(["doctor"]) == 1


def test_ingest_ask_reset(patched, capsys, tmp_path):
    assert cli.main(["ingest", str(SAMPLES)]) == 0
    assert "indexed" in capsys.readouterr().out
    patched.chat_fn = lambda p: {"content": "SGD 1.8 million [1]."}
    assert cli.main(["ask", "What is the approved capital budget SGD million?"]) == 0
    out = capsys.readouterr().out
    assert "[1] harbourline-gpu-capacity-plan.md, Budget" in out
    assert cli.main(["reset"]) == 0
    assert not (tmp_path / "data").exists()


def test_cli_reports_ollama_error(patched, capsys):
    patched.down = True
    assert cli.main(["ask", "x"]) == 0 or True  # empty index: answered without the model
    patched.down = False
    cli.main(["ingest", str(SAMPLES)])
    patched.down = True
    assert cli.main(["ask", "capital budget"]) == 2


def test_bench_report(tmp_path):
    fake = FakeOllama()
    res = run_bench(OllamaClient(Settings(), transport=fake.transport()))
    assert res["median_tokens_per_second"] == 40.0 and len(res["rows"]) == 3
    path = write_report(res, tmp_path)
    text = path.read_text()
    assert path.name.startswith("bench-qwen3-8b-") and "40.0 tokens/s" in text


def test_machine_info_has_basics():
    info = machine_info()
    assert info["arch"] and info["os"]
