# Design decisions

## 1. Ollama runs natively, not in Docker
Containers on macOS run in a Linux VM with no access to the Metal GPU. A model in Docker
on a Mac runs on CPU only. So Ollama runs on the host and the API (optionally in Docker)
reaches it over `host.docker.internal`. On Linux with NVIDIA, `compose.gpu.yml` moves
Ollama into a container with the GPU, and nothing else changes.

## 2. SQLite plus exact search as the default vector store
A personal or team knowledge base is thousands to tens of thousands of chunks. Exact cosine
search in NumPy over that is a few milliseconds on an M-series CPU, with no index to tune
and one file to back up or delete. Chroma is the second backend for when that stops being
true. Both sit behind one interface, so the switch is one variable.

## 3. Refuse before generating
If no chunk clears `LAB_MIN_SCORE`, the API answers "I can't find this in your documents."
without calling the chat model. This removes the most common RAG failure, the model
answering from its own memory, and saves a model call. The threshold is checked in CI
against the real embedding model.

## 4. Citations are checked, not trusted
The model is asked to cite `[n]`. The API keeps only numbers that map to sources it really
retrieved and returns source, section or page, score and excerpt. An answer is `grounded`
only if it cites at least one real source and is not a refusal.

## 5. Reasoning trace off by default
Qwen3 can emit a long reasoning trace. For document questions it adds latency and little
value, so `think` is false. A filter also drops inline `<think>` blocks in case a model or
older runtime still emits them, so the trace never reaches the user.

## 6. Agent tools are read-only and bounded
The agent can search documents, do arithmetic and read the clock. No shell, no file writes,
no network. The calculator walks the AST against a whitelist instead of calling `eval`.
The loop stops after four steps and returns every tool call it made.

## 7. One embedding model per index
Vectors from different embedding models are not comparable. The store records the model
and dimension and refuses to mix them; `make reset` then re-index.
