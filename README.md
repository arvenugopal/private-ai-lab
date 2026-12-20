# private-ai-lab

A private, fully offline AI lab for Apple Silicon. A local open-weight model (Qwen3 on
Ollama, Metal GPU), a FastAPI backend, a chat page, retrieval over your own documents with
citations, and a small tool-calling agent. No cloud inference, no API keys, nothing leaves
the machine.

This is a production-grade reference build for one machine, not a hosted service.

## Problem

Teams want LLMs on confidential material: contracts, runbooks, customer data, design
documents. Hosted APIs raise data residency and retention questions that many security
teams in banking, government and telecom will not sign off. The usual answer is "run it
yourself", but that skips the parts that decide whether it is usable:

- Does the model actually run on the GPU, or silently spill to CPU?
- How do you stop the model from answering from memory when it should answer from your documents?
- How do you show where an answer came from?
- What does the same design look like when it moves from a laptop to a GPU server?

This repo answers those on a MacBook, with the same code path a Linux GPU server would use.

## Architecture

```mermaid
flowchart LR
    U[Browser<br/>chat page] -->|127.0.0.1:8080| API

    subgraph Mac["Your Mac (no outbound calls)"]
        API[FastAPI backend<br/>privatelab.api]
        API --> RAG[RAG service<br/>retrieve, cite, refuse]
        API --> AG[Agent loop<br/>max 4 steps, read-only tools]
        AG --> RAG
        RAG --> VS[(Vector store<br/>SQLite file or Chroma)]
        ING[Ingestion<br/>md, txt, pdf, csv] --> VS
        RAG --> OL
        ING --> OL
        AG --> OL
        subgraph OL[Ollama on Metal GPU]
            M1[qwen3:8b<br/>chat and tools]
            M2[nomic-embed-text<br/>embeddings]
        end
    end
```

Request path for "Ask my documents":

1. The question is embedded locally (`nomic-embed-text`, with its `search_query:` prefix).
2. The vector store returns the closest chunks. Anything under `LAB_MIN_SCORE` is dropped.
3. If nothing is close enough, the API answers "I can't find this in your documents." without calling the chat model at all.
4. Otherwise Qwen3 gets numbered sources and strict rules: answer only from them, cite `[n]`.
5. The API keeps only citations that point at sources it actually retrieved, and marks the answer `grounded`.

## What is in it

| Part | File | Notes |
|---|---|---|
| Ollama client | `src/privatelab/ollama_client.py` | chat, streaming, tools, embeddings, `/api/ps` GPU share. Reasoning trace is never shown (`think: false`, plus a filter for inline `<think>` blocks). |
| Ingestion | `src/privatelab/documents.py` | Markdown keeps headings, PDF keeps page numbers, so citations say where. Content-hash IDs: unchanged files are skipped, changed files replace the old version. |
| Vector store | `src/privatelab/store.py` | Default: one SQLite file with exact cosine search in NumPy. Option: Chroma server in Docker. Same interface. Refuses to mix embedding models in one index. |
| RAG | `src/privatelab/rag.py` | Numbered sources, citation check, refusal path. |
| Agent | `src/privatelab/agent.py` | Native tool calling. Tools: `search_documents`, `calculate` (AST whitelist, no `eval`), `current_time`. Bounded loop, every step returned. |
| API and UI | `src/privatelab/api.py`, `static/index.html` | Chat (streamed), Ask my documents, Agent, upload, health. Binds to 127.0.0.1. |
| CLI | `src/privatelab/cli.py` | `lab doctor / ingest / ask / agent / bench / serve / reset` |
| Benchmark | `src/privatelab/bench.py` | Tokens per second from Ollama's own timers, written to `results/` with chip and memory. |

## Setup on your Mac

Needs an Apple Silicon Mac and Homebrew. Qwen3 8B needs about 5 GB of memory for the
model, so 16 GB of RAM is comfortable. With 8 GB, the setup script picks `qwen3:4b`.

```bash
git clone https://github.com/arvenugopal/private-ai-lab.git
cd private-ai-lab
make setup            # installs Ollama + uv, pulls models, builds .venv, runs lab doctor
```

What `make setup` checks at the end:

```
Ollama 0.x at http://127.0.0.1:11434
ok    model qwen3:8b
ok    model nomic-embed-text
ok    qwen3:8b: 100% on GPU, 6.x GB loaded
```

Then:

```bash
make gpu                       # raw `ollama ps`: PROCESSOR should read 100% GPU
make ingest-samples            # index the two fictional sample documents
make ask Q="How long are prompts and model outputs kept?"
make agent Q="How much of the capital budget is released in Q1 2027?"
make serve                     # open http://127.0.0.1:8080
make bench                     # writes results/bench-qwen3-8b-<date>.md
```

Your own documents: `make ingest DIR=~/Documents/work-notes`, or drag files into the
chat page. The index lives in `data/` and never leaves the machine.

Containers (optional): `make up` runs the API in Docker Desktop while Ollama stays native.
Containers on macOS cannot use the Metal GPU, so the model must run outside Docker for
acceleration. `make up-chroma` adds Chroma as the vector store.

## Configuration

All settings are `LAB_*` environment variables, see `.env.example`. The ones that matter:

| Variable | Default | Why change it |
|---|---|---|
| `LAB_CHAT_MODEL` | `qwen3:8b` | `qwen3:4b` on 8 GB Macs, `qwen3:14b` on 32 GB and up |
| `LAB_MIN_SCORE` | `0.45` | Raise to refuse more, lower to answer more |
| `LAB_THINK` | `false` | `true` shows better reasoning on hard questions, much slower |
| `LAB_VECTOR_BACKEND` | `sqlite` | `chroma` when the corpus grows past what exact search handles comfortably |

## Testing

- **Unit tests** (58, about 95 percent coverage) run against a fake Ollama on
  `httpx.MockTransport`, so they need no GPU and no model. `make test`.
- **Real Chroma**: CI starts `chromadb/chroma` and runs the store against it.
- **Real model end to end**: CI starts the `ollama/ollama` image, pulls `qwen3:0.6b` and
  `nomic-embed-text`, and checks health, retrieval on the right section, refusal on an
  unrelated question, a grounded answer, streaming with no reasoning leak, and the agent.
- **Container**: CI builds the image, starts it and checks the health endpoint.

## Results

Generation speed on your own Mac comes from `make bench`, which writes a dated file to
`results/` with the chip, memory, GPU share and tokens per second. Commit that file to
record the run. CI also uploads a CPU-only run on `qwen3:0.6b` as the `ci-bench` artifact,
which is a floor, not a Mac number.

## Design decisions

Short records of the choices and their trade-offs are in [docs/decisions.md](docs/decisions.md).

## Roadmap

1. Done: local model on Metal, chat, RAG with citations, tool-calling agent, benchmark.
2. Evaluation set: 50 to 200 questions with expected sources, grounded-answer rate as a release gate.
3. Hybrid retrieval: BM25 plus vectors, then a small reranker.
4. Move to a Linux GPU server: [docs/roadmap-linux-gpu.md](docs/roadmap-linux-gpu.md). Same API, Ollama or vLLM behind it, `compose.gpu.yml` ready.
5. Access control per document collection and an audit log of questions and sources.

## Licence

MIT. The sample documents describe a fictional bank and are made up.
