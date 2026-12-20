"""Settings, read from LAB_* environment variables (see .env.example)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


def _env(name: str, default: str) -> str:
    return os.environ.get(f"LAB_{name}", default)


@dataclass(frozen=True)
class Settings:
    ollama_url: str = "http://127.0.0.1:11434"
    chat_model: str = "qwen3:8b"
    embed_model: str = "nomic-embed-text"
    vector_backend: str = "sqlite"  # "sqlite" (default, no extra service) or "chroma"
    chroma_url: str = "http://127.0.0.1:8000"
    data_dir: Path = field(default_factory=lambda: Path("data"))
    chunk_size: int = 900  # characters
    chunk_overlap: int = 150
    top_k: int = 4
    min_score: float = 0.45  # cosine; below this a chunk is not used as evidence
    think: bool = False  # Qwen3 reasoning trace; off keeps answers fast
    timeout_s: float = 300.0

    @classmethod
    def from_env(cls) -> Settings:
        d = cls()
        return cls(
            ollama_url=_env("OLLAMA_URL", d.ollama_url).rstrip("/"),
            chat_model=_env("CHAT_MODEL", d.chat_model),
            embed_model=_env("EMBED_MODEL", d.embed_model),
            vector_backend=_env("VECTOR_BACKEND", d.vector_backend).lower(),
            chroma_url=_env("CHROMA_URL", d.chroma_url).rstrip("/"),
            data_dir=Path(_env("DATA_DIR", str(d.data_dir))),
            chunk_size=int(_env("CHUNK_SIZE", str(d.chunk_size))),
            chunk_overlap=int(_env("CHUNK_OVERLAP", str(d.chunk_overlap))),
            top_k=int(_env("TOP_K", str(d.top_k))),
            min_score=float(_env("MIN_SCORE", str(d.min_score))),
            think=_env("THINK", "false").lower() in {"1", "true", "yes"},
            timeout_s=float(_env("TIMEOUT_S", str(d.timeout_s))),
        )
