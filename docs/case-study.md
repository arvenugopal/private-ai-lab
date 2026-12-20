# Case study: a private AI lab on a MacBook

## Context
I wanted a private environment to work with open-weight models on confidential material,
with no cloud inference, and to understand what it takes to make local RAG trustworthy
before designing the same thing for a team.

## What I built
- Qwen3 on Ollama, running fully on the Mac's Metal GPU, checked with `lab doctor`.
- A FastAPI backend and a browser chat page bound to localhost.
- Local embeddings and a vector store (SQLite by default, Chroma as an option).
- Retrieval with numbered citations, a refusal path when the documents do not contain the
  answer, and a citation check in code.
- A small tool-calling agent with read-only tools and a bounded loop.
- A benchmark that records tokens per second with the chip and memory it ran on.

## What I learned
- GPU offload is the first thing to check. If the model does not fit in memory, part of it
  runs on CPU and speed drops sharply. `ollama ps` shows it; the doctor command flags it.
- The refusal path matters more than the prompt. Dropping weak matches before the model is
  called stops most answers from memory.
- Containers on a Mac cannot reach the GPU, so the model runs natively and the app runs
  wherever is convenient.
- Keeping the vector store behind one interface means the laptop and the server builds
  differ by configuration, not code.

## Next
An evaluation set as a release gate, hybrid retrieval, then the move to a Linux GPU server
with a concurrent serving engine, access control per collection and an audit log.
