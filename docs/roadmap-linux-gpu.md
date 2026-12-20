# From a Mac to a Linux GPU server

The laptop build proves the design. A team service needs more concurrency, larger models
and central control. The application code does not change; the runtime around it does.

## Step 1: same stack, NVIDIA GPU
- Ubuntu 24.04 LTS, NVIDIA driver and the NVIDIA Container Toolkit.
- `docker compose -f docker-compose.yml -f compose.gpu.yml up -d`
- Ollama now runs in a container with the GPU. Pull the same models, run `lab doctor`.
- Bind to a private interface only and put a reverse proxy with TLS and SSO in front.

## Step 2: a serving engine built for concurrency
Ollama is the right tool for one user. For tens to hundreds of users, a server with
continuous batching and paged KV cache (vLLM or similar) serves far more requests per GPU.
It exposes an OpenAI-style API, so only the client class changes. Run `lab bench` before
and after and keep both result files.

## Step 3: sizing
- Memory: weights (about 0.6 GB per billion parameters at 4-bit, about 2 GB at 16-bit) plus
  KV cache, which grows with context length and concurrent users.
- Start with one 24 GB or 48 GB GPU for an 8B to 14B model; measure time to first token and
  tokens per second at your expected concurrency before buying more.

## Step 4: controls a security team will ask for
- Document collections with access groups, enforced at retrieval time.
- Audit log: who asked what, which sources were returned, which model answered.
- Evaluation gate: a fixed question set with expected sources; a new model or prompt ships
  only if the grounded-answer rate holds.
- No outbound network from the inference hosts.
