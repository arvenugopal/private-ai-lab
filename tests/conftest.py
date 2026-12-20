import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))

from fakes import FakeOllama  # noqa: E402

from privatelab.config import Settings  # noqa: E402
from privatelab.ollama_client import OllamaClient  # noqa: E402
from privatelab.rag import Lab  # noqa: E402
from privatelab.store import SQLiteStore  # noqa: E402

SAMPLES = Path(__file__).resolve().parent.parent / "sample-docs"


@pytest.fixture
def settings(tmp_path):
    return Settings(data_dir=tmp_path / "data", chunk_size=400, chunk_overlap=60)


@pytest.fixture
def fake():
    return FakeOllama()


@pytest.fixture
def lab(settings, fake):
    client = OllamaClient(settings, transport=fake.transport())
    return Lab(settings, client, SQLiteStore(settings.data_dir / "t.sqlite3"))
