"""A fake Ollama server on httpx.MockTransport, so tests run without a GPU or model."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable

import httpx

DIM = 64
STOP = {"the", "a", "an", "is", "of", "to", "and", "in", "for", "on", "what", "how", "does", "do"}


def embed_text(text: str) -> list[float]:
    text = re.sub(r"^search_(query|document): ", "", text)
    v = [0.0] * DIM
    for w in re.findall(r"[a-z0-9]+", text.lower()):
        if w in STOP:
            continue
        h = int(hashlib.md5(w.encode()).hexdigest(), 16)
        v[h % DIM] += 1.0
    return v


class FakeOllama:
    def __init__(self, chat: Callable[[dict], dict] | None = None, models=None, gpu=1.0):
        self.calls: list[tuple[str, dict]] = []
        self.chat_fn = chat or (lambda p: {"content": "Answer from the model [1]."})
        self.models = models if models is not None else ["qwen3:8b", "nomic-embed-text:latest"]
        self.gpu = gpu
        self.down = False

    def handler(self, request: httpx.Request) -> httpx.Response:
        if self.down:
            raise httpx.ConnectError("connection refused", request=request)
        path = request.url.path
        body = json.loads(request.content) if request.content else {}
        self.calls.append((path, body))
        if path == "/api/version":
            return httpx.Response(200, json={"version": "0.40.25"})
        if path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": m} for m in self.models]})
        if path == "/api/ps":
            size = 6_000_000_000
            return httpx.Response(
                200,
                json={
                    "models": [
                        {"name": "qwen3:8b", "size": size, "size_vram": int(size * self.gpu)}
                    ]
                },
            )
        if path == "/api/embed":
            return httpx.Response(200, json={"embeddings": [embed_text(t) for t in body["input"]]})
        if path == "/api/chat":
            out = self.chat_fn(body)
            msg = {"role": "assistant", "content": out.get("content", "")}
            if out.get("tool_calls"):
                msg["tool_calls"] = out["tool_calls"]
            if body.get("stream"):
                text = msg["content"]
                parts = out.get("stream_parts") or [text[i : i + 5] for i in range(0, len(text), 5)]
                lines = [json.dumps({"message": {"content": p}, "done": False}) for p in parts]
                lines.append(json.dumps({"message": {"content": ""}, "done": True}))
                return httpx.Response(200, content="\n".join(lines).encode())
            return httpx.Response(
                200,
                json={
                    "message": msg,
                    "done": True,
                    "prompt_eval_count": 50,
                    "eval_count": 40,
                    "eval_duration": 1_000_000_000,
                    "total_duration": 1_500_000_000,
                    "load_duration": 100_000_000,
                },
            )
        return httpx.Response(404, json={"error": "not found"})

    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self.handler)

    def chat_calls(self) -> int:
        return sum(1 for p, _ in self.calls if p == "/api/chat")
