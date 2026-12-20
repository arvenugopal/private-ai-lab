"""Thin client for the local Ollama HTTP API. The only network peer of this app."""

from __future__ import annotations

import json
import re
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any

import httpx

from .config import Settings

_THINK_RE = re.compile(r"<think>.*?</think>\s*", re.DOTALL)

# Embedding models that expect task prefixes on their input.
_PREFIXES = {
    "nomic-embed-text": ("search_query: ", "search_document: "),
}


class OllamaError(RuntimeError):
    pass


@dataclass
class ChatResult:
    content: str
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    prompt_tokens: int = 0
    output_tokens: int = 0
    eval_seconds: float = 0.0
    total_seconds: float = 0.0
    load_seconds: float = 0.0

    @property
    def tokens_per_second(self) -> float:
        return self.output_tokens / self.eval_seconds if self.eval_seconds else 0.0


def strip_thinking(text: str) -> str:
    """Drop any inline <think> block a reasoning model may still emit."""
    return _THINK_RE.sub("", text).strip()


def _drop_think(text: str, in_think: bool) -> tuple[str, bool]:
    """Remove <think>..</think> spans from a streamed chunk, carrying state across chunks."""
    out: list[str] = []
    while text:
        if in_think:
            j = text.find("</think>")
            if j < 0:
                return "".join(out), True
            text, in_think = text[j + len("</think>") :].lstrip(), False
        else:
            i = text.find("<think>")
            if i < 0:
                out.append(text)
                break
            out.append(text[:i])
            text, in_think = text[i + len("<think>") :], True
    return "".join(out), in_think


def _prefixes(model: str) -> tuple[str, str]:
    base = model.split(":", 1)[0]
    return _PREFIXES.get(base, ("", ""))


class OllamaClient:
    def __init__(self, settings: Settings, transport: httpx.BaseTransport | None = None):
        self.s = settings
        self._http = httpx.Client(
            base_url=settings.ollama_url, timeout=settings.timeout_s, transport=transport
        )

    def close(self) -> None:
        self._http.close()

    # -- low level -----------------------------------------------------------------
    def _post(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        try:
            r = self._http.post(path, json=payload)
        except httpx.HTTPError as e:  # connection refused, timeout
            raise OllamaError(f"Ollama not reachable at {self.s.ollama_url}: {e}") from e
        if r.status_code >= 400:
            raise OllamaError(f"Ollama {path} returned {r.status_code}: {r.text[:300]}")
        return r.json()

    def _get(self, path: str) -> dict[str, Any]:
        try:
            r = self._http.get(path)
        except httpx.HTTPError as e:
            raise OllamaError(f"Ollama not reachable at {self.s.ollama_url}: {e}") from e
        r.raise_for_status()
        return r.json()

    # -- health / diagnostics ------------------------------------------------------
    def version(self) -> str:
        return self._get("/api/version").get("version", "unknown")

    def models(self) -> list[str]:
        return [m["name"] for m in self._get("/api/tags").get("models", [])]

    def running(self) -> list[dict[str, Any]]:
        """Loaded models with how much of each sits in GPU memory (like `ollama ps`)."""
        out = []
        for m in self._get("/api/ps").get("models", []):
            size, vram = m.get("size", 0), m.get("size_vram", 0)
            out.append(
                {
                    "name": m.get("name"),
                    "size_gb": round(size / 1e9, 2),
                    "gpu_percent": round(100 * vram / size) if size else 0,
                    "context": m.get("context_length"),
                }
            )
        return out

    # -- embeddings ----------------------------------------------------------------
    def embed(self, texts: list[str], kind: str = "document") -> list[list[float]]:
        if not texts:
            return []
        q, d = _prefixes(self.s.embed_model)
        prefix = q if kind == "query" else d
        data = self._post(
            "/api/embed", {"model": self.s.embed_model, "input": [prefix + t for t in texts]}
        )
        vecs = data.get("embeddings") or []
        if len(vecs) != len(texts):
            raise OllamaError("embedding count does not match input count")
        return vecs

    # -- chat ----------------------------------------------------------------------
    def _chat_payload(self, messages, tools, stream, temperature) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.s.chat_model,
            "messages": messages,
            "stream": stream,
            "think": self.s.think,
            "options": {"temperature": temperature},
        }
        if tools:
            payload["tools"] = tools
        return payload

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.2,
    ) -> ChatResult:
        data = self._post("/api/chat", self._chat_payload(messages, tools, False, temperature))
        msg = data.get("message", {})
        return ChatResult(
            content=strip_thinking(msg.get("content", "")),
            tool_calls=msg.get("tool_calls") or [],
            prompt_tokens=data.get("prompt_eval_count", 0),
            output_tokens=data.get("eval_count", 0),
            eval_seconds=data.get("eval_duration", 0) / 1e9,
            total_seconds=data.get("total_duration", 0) / 1e9,
            load_seconds=data.get("load_duration", 0) / 1e9,
        )

    def chat_stream(
        self, messages: list[dict[str, Any]], temperature: float = 0.2
    ) -> Iterator[str]:
        """Yield answer tokens as they arrive. Reasoning tokens are never yielded."""
        payload = self._chat_payload(messages, None, True, temperature)
        in_think = False
        try:
            with self._http.stream("POST", "/api/chat", json=payload) as r:
                if r.status_code >= 400:
                    r.read()
                    raise OllamaError(f"Ollama /api/chat returned {r.status_code}: {r.text[:300]}")
                for line in r.iter_lines():
                    if not line:
                        continue
                    chunk = json.loads(line)
                    piece, in_think = _drop_think(
                        chunk.get("message", {}).get("content", ""), in_think
                    )
                    if piece:
                        yield piece
                    if chunk.get("done"):
                        break
        except httpx.HTTPError as e:
            raise OllamaError(f"Ollama not reachable at {self.s.ollama_url}: {e}") from e
