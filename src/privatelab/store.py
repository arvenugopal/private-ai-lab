"""Vector stores. SQLite is the default: one local file, no extra service.

Chroma (in Docker) is the second backend, for when the corpus outgrows brute-force search.
Both keep the same contract, so the rest of the app does not care which one runs.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

from .documents import Chunk


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float  # cosine similarity, higher is closer


class VectorStore(Protocol):
    def has_document(self, doc_id: str) -> bool: ...
    def add(self, chunks: list[Chunk], vectors: list[list[float]], model: str) -> None: ...
    def search(self, vector: list[float], k: int) -> list[Hit]: ...
    def documents(self) -> list[dict]: ...
    def delete_document(self, doc_id: str) -> int: ...
    def count(self) -> int: ...


def _normalise(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    n[n == 0] = 1.0
    return v / n


class SQLiteStore:
    """Chunks and float32 vectors in SQLite; exact cosine search in NumPy.

    Exact search over a few tens of thousands of chunks takes milliseconds on an M-series
    CPU, which is the right size for a personal knowledge base. No index to tune.
    """

    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(path), check_same_thread=False)
        self.db.execute(
            """CREATE TABLE IF NOT EXISTS chunks(
                id TEXT PRIMARY KEY, doc_id TEXT NOT NULL, source TEXT NOT NULL,
                location TEXT NOT NULL, text TEXT NOT NULL, model TEXT NOT NULL,
                dim INTEGER NOT NULL, vec BLOB NOT NULL)"""
        )
        self.db.execute("CREATE INDEX IF NOT EXISTS ix_doc ON chunks(doc_id)")
        self.db.commit()
        self._cache: tuple[list[Chunk], np.ndarray] | None = None

    def has_document(self, doc_id: str) -> bool:
        return (
            self.db.execute("SELECT 1 FROM chunks WHERE doc_id=? LIMIT 1", (doc_id,)).fetchone()
            is not None
        )

    def add(self, chunks: list[Chunk], vectors: list[list[float]], model: str) -> None:
        if len(chunks) != len(vectors):
            raise ValueError("chunks and vectors differ in length")
        dims = {len(v) for v in vectors}
        existing = self.db.execute("SELECT DISTINCT dim, model FROM chunks").fetchall()
        if existing and (dims - {existing[0][0]} or model != existing[0][1]):
            raise ValueError(
                f"store holds {existing[0][1]} vectors of dim {existing[0][0]}; "
                f"re-index (make reset) before switching embedding model to {model}"
            )
        rows = [
            (
                c.id,
                c.doc_id,
                c.source,
                c.location,
                c.text,
                model,
                len(v),
                np.asarray(v, dtype=np.float32).tobytes(),
            )
            for c, v in zip(chunks, vectors, strict=True)
        ]
        self.db.executemany("INSERT OR REPLACE INTO chunks VALUES (?,?,?,?,?,?,?,?)", rows)
        self.db.commit()
        self._cache = None

    def _load(self) -> tuple[list[Chunk], np.ndarray]:
        if self._cache is None:
            rows = self.db.execute(
                "SELECT id, doc_id, source, location, text, vec FROM chunks ORDER BY id"
            ).fetchall()
            chunks = [Chunk(r[0], r[1], r[2], r[3], r[4]) for r in rows]
            mat = (
                _normalise(np.vstack([np.frombuffer(r[5], dtype=np.float32) for r in rows]))
                if rows
                else np.zeros((0, 0), dtype=np.float32)
            )
            self._cache = (chunks, mat)
        return self._cache

    def search(self, vector: list[float], k: int) -> list[Hit]:
        chunks, mat = self._load()
        if not chunks:
            return []
        q = _normalise(np.asarray(vector, dtype=np.float32)[None, :])[0]
        if q.shape[0] != mat.shape[1]:
            raise ValueError("query vector dimension does not match the store")
        scores = mat @ q
        top = np.argsort(-scores)[:k]
        return [Hit(chunks[i], float(scores[i])) for i in top]

    def documents(self) -> list[dict]:
        rows = self.db.execute(
            "SELECT doc_id, source, COUNT(*) FROM chunks GROUP BY doc_id, source ORDER BY source"
        ).fetchall()
        return [{"doc_id": r[0], "source": r[1], "chunks": r[2]} for r in rows]

    def delete_document(self, doc_id: str) -> int:
        n = self.db.execute("DELETE FROM chunks WHERE doc_id=?", (doc_id,)).rowcount
        self.db.commit()
        self._cache = None
        return n

    def count(self) -> int:
        return self.db.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]


class ChromaStore:
    """Same contract on a Chroma server (docker compose --profile chroma)."""

    def __init__(self, url: str, collection: str = "private_ai_lab", client=None):
        if client is None:  # pragma: no cover - needs a running server
            from urllib.parse import urlparse

            import chromadb

            u = urlparse(url)
            client = chromadb.HttpClient(host=u.hostname, port=u.port or 8000)
        self.col = client.get_or_create_collection(collection, metadata={"hnsw:space": "cosine"})

    def has_document(self, doc_id: str) -> bool:
        return bool(self.col.get(where={"doc_id": doc_id}, limit=1)["ids"])

    def add(self, chunks: list[Chunk], vectors: list[list[float]], model: str) -> None:
        self.col.upsert(
            ids=[c.id for c in chunks],
            embeddings=vectors,
            documents=[c.text for c in chunks],
            metadatas=[
                {"doc_id": c.doc_id, "source": c.source, "location": c.location, "model": model}
                for c in chunks
            ],
        )

    def search(self, vector: list[float], k: int) -> list[Hit]:
        res = self.col.query(query_embeddings=[vector], n_results=k)
        hits = []
        for cid, text, meta, dist in zip(
            res["ids"][0],
            res["documents"][0],
            res["metadatas"][0],
            res["distances"][0],
            strict=True,
        ):
            chunk = Chunk(cid, meta["doc_id"], meta["source"], meta.get("location", ""), text)
            hits.append(Hit(chunk, 1.0 - float(dist)))  # cosine distance -> similarity
        return hits

    def documents(self) -> list[dict]:
        metas = self.col.get(include=["metadatas"])["metadatas"]
        agg: dict[str, dict] = {}
        for m in metas:
            d = agg.setdefault(
                m["doc_id"], {"doc_id": m["doc_id"], "source": m["source"], "chunks": 0}
            )
            d["chunks"] += 1
        return sorted(agg.values(), key=lambda d: d["source"])

    def delete_document(self, doc_id: str) -> int:
        ids = self.col.get(where={"doc_id": doc_id})["ids"]
        if ids:
            self.col.delete(ids=ids)
        return len(ids)

    def count(self) -> int:
        return self.col.count()


def open_store(backend: str, data_dir: Path, chroma_url: str) -> VectorStore:
    if backend == "sqlite":
        return SQLiteStore(data_dir / "lab.sqlite3")
    if backend == "chroma":
        return ChromaStore(chroma_url)
    raise ValueError(f"unknown vector backend {backend!r}; use sqlite or chroma")
