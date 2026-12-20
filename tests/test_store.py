import pytest

from privatelab.documents import Chunk
from privatelab.store import ChromaStore, SQLiteStore, open_store


def _c(i, doc="d1", text="t"):
    return Chunk(f"{doc}-{i:04d}", doc, f"{doc}.md", "", text)


def test_sqlite_search_orders_by_cosine(tmp_path):
    s = SQLiteStore(tmp_path / "s.db")
    s.add([_c(0), _c(1), _c(2)], [[1, 0, 0], [0.7, 0.7, 0], [0, 0, 1]], "m")
    hits = s.search([1, 0.1, 0], k=2)
    assert [h.chunk.id for h in hits] == ["d1-0000", "d1-0001"]
    assert hits[0].score > hits[1].score > 0.5


def test_sqlite_persists_and_deletes(tmp_path):
    p = tmp_path / "s.db"
    SQLiteStore(p).add([_c(0), _c(1, "d2")], [[1, 0], [0, 1]], "m")
    s = SQLiteStore(p)
    assert s.count() == 2 and s.has_document("d2")
    assert s.delete_document("d2") == 1
    assert s.count() == 1 and not s.has_document("d2")
    assert [d["source"] for d in s.documents()] == ["d1.md"]


def test_sqlite_refuses_mixed_embedding_models(tmp_path):
    s = SQLiteStore(tmp_path / "s.db")
    s.add([_c(0)], [[1, 0, 0]], "model-a")
    with pytest.raises(ValueError, match="re-index"):
        s.add([_c(1)], [[1, 0, 0, 0]], "model-b")


def test_empty_search(tmp_path):
    assert SQLiteStore(tmp_path / "s.db").search([1, 0], 3) == []


class FakeCollection:
    def __init__(self):
        self.rows = {}

    def upsert(self, ids, embeddings, documents, metadatas):
        for i, e, d, m in zip(ids, embeddings, documents, metadatas, strict=True):
            self.rows[i] = (e, d, m)

    def get(self, where=None, limit=None, include=None):
        ids = [
            i for i, (_, _, m) in self.rows.items() if not where or m["doc_id"] == where["doc_id"]
        ]
        ids = ids[:limit] if limit else ids
        return {"ids": ids, "metadatas": [self.rows[i][2] for i in ids]}

    def query(self, query_embeddings, n_results):
        import numpy as np

        q = np.array(query_embeddings[0], dtype=float)
        scored = []
        for i, (e, d, m) in self.rows.items():
            e = np.array(e, dtype=float)
            sim = float(e @ q / (np.linalg.norm(e) * np.linalg.norm(q)))
            scored.append((1 - sim, i, d, m))
        scored.sort()
        top = scored[:n_results]
        return {
            "ids": [[t[1] for t in top]],
            "documents": [[t[2] for t in top]],
            "metadatas": [[t[3] for t in top]],
            "distances": [[t[0] for t in top]],
        }

    def delete(self, ids):
        for i in ids:
            self.rows.pop(i)

    def count(self):
        return len(self.rows)


class FakeChroma:
    def __init__(self):
        self.col = FakeCollection()

    def get_or_create_collection(self, name, metadata):
        assert metadata == {"hnsw:space": "cosine"}
        return self.col


def test_chroma_store_contract():
    s = ChromaStore("http://x:8000", client=FakeChroma())
    s.add([_c(0), _c(1, "d2")], [[1, 0], [0, 1]], "m")
    hits = s.search([1, 0.05], k=1)
    assert hits[0].chunk.doc_id == "d1" and hits[0].score > 0.9
    assert s.has_document("d2") and s.count() == 2
    assert {d["source"] for d in s.documents()} == {"d1.md", "d2.md"}
    assert s.delete_document("d2") == 1 and s.count() == 1


def test_open_store_unknown(tmp_path):
    with pytest.raises(ValueError):
        open_store("faiss", tmp_path, "")
