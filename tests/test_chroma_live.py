"""ChromaStore against a real Chroma server (CI runs one as a service container)."""

import os
import uuid

import pytest

from privatelab.documents import Chunk
from privatelab.store import ChromaStore

URL = os.environ.get("LAB_CHROMA_TEST_URL")
pytestmark = pytest.mark.skipif(not URL, reason="set LAB_CHROMA_TEST_URL to a Chroma server")


def test_real_chroma_round_trip():
    s = ChromaStore(URL, collection=f"t{uuid.uuid4().hex[:8]}")
    a = Chunk("d1-0000", "d1", "a.md", "Intro", "alpha")
    b = Chunk("d2-0000", "d2", "b.md", "", "beta")
    s.add([a, b], [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], "m")
    hits = s.search([0.9, 0.1, 0.0], k=1)
    assert hits[0].chunk == a and hits[0].score > 0.9
    assert s.has_document("d2") and s.count() == 2
    assert s.delete_document("d2") == 1 and s.count() == 1
