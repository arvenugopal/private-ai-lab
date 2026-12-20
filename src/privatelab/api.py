"""FastAPI backend: chat, ingestion, RAG with citations, agent, health. Binds to localhost."""

from __future__ import annotations

from dataclasses import asdict
from functools import lru_cache
from pathlib import Path

from fastapi import Depends, FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from . import __version__
from .agent import Agent
from .config import Settings
from .ollama_client import OllamaClient, OllamaError
from .rag import Lab
from .store import open_store

STATIC = Path(__file__).parent / "static"
MAX_UPLOAD_BYTES = 25 * 1024 * 1024


@lru_cache(maxsize=1)
def get_lab() -> Lab:
    s = Settings.from_env()
    return Lab(s, OllamaClient(s), open_store(s.vector_backend, s.data_dir, s.chroma_url))


class ChatMessage(BaseModel):
    role: str = Field(pattern="^(user|assistant)$")
    content: str = Field(max_length=20_000)


class ChatRequest(BaseModel):
    messages: list[ChatMessage] = Field(min_length=1, max_length=50)


class Question(BaseModel):
    question: str = Field(min_length=1, max_length=4_000)


app = FastAPI(title="Private AI Lab", version=__version__)


@app.exception_handler(OllamaError)
def _ollama_down(_, exc: OllamaError):
    return JSONResponse(status_code=503, content={"detail": str(exc)})


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/api/health")
def health(lab: Lab = Depends(get_lab)):
    s = lab.s
    out = {
        "app": __version__,
        "chat_model": s.chat_model,
        "embed_model": s.embed_model,
        "vector_backend": s.vector_backend,
        "chunks": lab.store.count(),
    }
    try:
        installed = lab.llm.models()
        out |= {
            "ollama": lab.llm.version(),
            "models_ready": {
                m: any(i == m or i == f"{m}:latest" for i in installed)
                for m in (s.chat_model, s.embed_model)
            },
            "loaded": lab.llm.running(),
        }
        out["status"] = "ok" if all(out["models_ready"].values()) else "models_missing"
    except OllamaError as e:
        out |= {"status": "ollama_unreachable", "error": str(e)}
    return out


@app.post("/api/chat")
def chat(req: ChatRequest, lab: Lab = Depends(get_lab)):
    """Plain chat with the local model, streamed as text."""
    msgs = [m.model_dump() for m in req.messages]
    stream = lab.llm.chat_stream(msgs)
    try:
        first = next(stream)  # surface "Ollama down" as 503 before streaming starts
    except StopIteration:
        first = ""

    def gen():
        yield first
        yield from stream

    return StreamingResponse(gen(), media_type="text/plain; charset=utf-8")


@app.post("/api/documents")
async def upload(files: list[UploadFile] = File(...), lab: Lab = Depends(get_lab)):
    results = []
    for f in files:
        data = await f.read(MAX_UPLOAD_BYTES + 1)
        if len(data) > MAX_UPLOAD_BYTES:
            raise HTTPException(413, f"{f.filename} is larger than 25 MB")
        try:
            results.append(lab.ingest_bytes(Path(f.filename or "upload.txt").name, data))
        except ValueError as e:
            raise HTTPException(415, str(e)) from e
    return {"results": results, "chunks_total": lab.store.count()}


@app.get("/api/documents")
def documents(lab: Lab = Depends(get_lab)):
    return {"documents": lab.store.documents()}


@app.delete("/api/documents/{doc_id}")
def delete(doc_id: str, lab: Lab = Depends(get_lab)):
    n = lab.store.delete_document(doc_id)
    if not n:
        raise HTTPException(404, "no such document")
    return {"deleted_chunks": n}


@app.post("/api/ask")
def ask(q: Question, lab: Lab = Depends(get_lab)):
    """Answer from your documents only, with numbered citations."""
    return asdict(lab.ask(q.question))


@app.post("/api/agent")
def agent(q: Question, lab: Lab = Depends(get_lab)):
    return asdict(Agent(lab).run(q.question))
