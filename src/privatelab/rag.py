"""Ingestion and retrieval-augmented answers with numbered citations."""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from pathlib import Path

from .config import Settings
from .documents import SUPPORTED, chunk_document
from .ollama_client import OllamaClient
from .store import Hit, VectorStore

NOT_FOUND = "I can't find this in your documents."

SYSTEM_PROMPT = f"""You answer questions using only the numbered sources provided.
Rules:
- Use only facts stated in the sources. Do not use outside knowledge.
- After each sentence that uses a source, cite it like [1] or [2][3].
- If the sources do not contain the answer, reply exactly: {NOT_FOUND}
- Be concise and specific. Keep numbers, names and dates exactly as written."""

_CITE = re.compile(r"\[(\d{1,2})\]")
EMBED_BATCH = 32


@dataclass
class Citation:
    n: int
    source: str
    location: str
    score: float
    excerpt: str


@dataclass
class Answer:
    answer: str
    citations: list[Citation] = field(default_factory=list)
    grounded: bool = False
    retrieved: int = 0
    seconds: float = 0.0
    tokens_per_second: float = 0.0


class Lab:
    """The application core shared by the API, the CLI and the agent tools."""

    def __init__(self, settings: Settings, client: OllamaClient, store: VectorStore):
        self.s, self.llm, self.store = settings, client, store

    # -- ingestion -----------------------------------------------------------------
    def ingest_bytes(self, name: str, data: bytes) -> dict:
        doc_id, chunks = chunk_document(name, data, self.s.chunk_size, self.s.chunk_overlap)
        if not chunks:
            return {"source": name, "doc_id": doc_id, "status": "empty", "chunks": 0}
        if self.store.has_document(doc_id):
            return {"source": name, "doc_id": doc_id, "status": "unchanged", "chunks": len(chunks)}
        # a changed file gets a new doc_id; drop older versions of the same file name
        for d in self.store.documents():
            if d["source"] == name:
                self.store.delete_document(d["doc_id"])
        vectors: list[list[float]] = []
        for i in range(0, len(chunks), EMBED_BATCH):
            batch = chunks[i : i + EMBED_BATCH]
            vectors += self.llm.embed([c.text for c in batch], kind="document")
        self.store.add(chunks, vectors, self.s.embed_model)
        return {"source": name, "doc_id": doc_id, "status": "indexed", "chunks": len(chunks)}

    def ingest_path(self, path: Path) -> list[dict]:
        files = [path] if path.is_file() else sorted(p for p in path.rglob("*") if p.is_file())
        results = []
        for f in files:
            if f.suffix.lower() in SUPPORTED and not f.name.startswith("."):
                results.append(self.ingest_bytes(f.name, f.read_bytes()))
        return results

    # -- retrieval -----------------------------------------------------------------
    def retrieve(self, question: str, k: int | None = None) -> list[Hit]:
        if self.store.count() == 0:
            return []
        [qvec] = self.llm.embed([question], kind="query")
        hits = self.store.search(qvec, k or self.s.top_k)
        return [h for h in hits if h.score >= self.s.min_score]

    @staticmethod
    def format_sources(hits: list[Hit]) -> str:
        blocks = []
        for i, h in enumerate(hits, start=1):
            where = f", {h.chunk.location}" if h.chunk.location else ""
            blocks.append(f"[{i}] ({h.chunk.source}{where})\n{h.chunk.text}")
        return "\n\n".join(blocks)

    def ask(self, question: str) -> Answer:
        t0 = time.perf_counter()
        hits = self.retrieve(question)
        if not hits:  # nothing close enough: refuse without spending a model call
            return Answer(NOT_FOUND, seconds=round(time.perf_counter() - t0, 2))
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": f"Sources:\n\n{self.format_sources(hits)}\n\nQuestion: {question}",
            },
        ]
        res = self.llm.chat(messages, temperature=0.1)
        cited = sorted({int(n) for n in _CITE.findall(res.content) if 1 <= int(n) <= len(hits)})
        citations = [
            Citation(
                n=n,
                source=hits[n - 1].chunk.source,
                location=hits[n - 1].chunk.location,
                score=round(hits[n - 1].score, 3),
                excerpt=hits[n - 1].chunk.text[:280],
            )
            for n in cited
        ]
        refused = NOT_FOUND.lower().rstrip(".") in res.content.lower()
        return Answer(
            answer=res.content,
            citations=citations,
            grounded=bool(citations) and not refused,
            retrieved=len(hits),
            seconds=round(time.perf_counter() - t0, 2),
            tokens_per_second=round(res.tokens_per_second, 1),
        )
