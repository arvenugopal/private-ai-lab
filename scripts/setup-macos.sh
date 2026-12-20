#!/usr/bin/env bash
# One-time setup on an Apple Silicon Mac. Safe to run again.
# Installs Ollama and uv with Homebrew, picks a Qwen3 size that fits your memory,
# pulls the models, builds the Python env and runs the health check.
set -euo pipefail

say() { printf '\n==> %s\n' "$*"; }

[[ "$(uname -s)" == "Darwin" && "$(uname -m)" == "arm64" ]] || {
  echo "This script is for Apple Silicon Macs. On Linux, see docs/roadmap-linux-gpu.md."; exit 1; }
command -v brew >/dev/null || { echo "Install Homebrew first: https://brew.sh"; exit 1; }

say "Installing Ollama and uv (skipped if present)"
command -v ollama >/dev/null || brew install ollama
command -v uv >/dev/null || brew install uv

say "Starting Ollama"
if ! curl -sf http://127.0.0.1:11434/api/version >/dev/null; then
  brew services start ollama
  for _ in $(seq 1 20); do curl -sf http://127.0.0.1:11434/api/version >/dev/null && break; sleep 1; done
fi
curl -sf http://127.0.0.1:11434/api/version || { echo "Ollama did not start"; exit 1; }

mem_gb=$(( $(sysctl -n hw.memsize) / 1073741824 ))
chip=$(sysctl -n machdep.cpu.brand_string)
if [[ -z "${LAB_CHAT_MODEL:-}" ]]; then
  if (( mem_gb >= 16 )); then LAB_CHAT_MODEL="qwen3:8b"; else LAB_CHAT_MODEL="qwen3:4b"; fi
fi
LAB_EMBED_MODEL="${LAB_EMBED_MODEL:-nomic-embed-text}"
say "$chip with ${mem_gb} GB: using $LAB_CHAT_MODEL and $LAB_EMBED_MODEL"

[[ -f .env ]] || cp .env.example .env
sed -i '' "s|^LAB_CHAT_MODEL=.*|LAB_CHAT_MODEL=$LAB_CHAT_MODEL|" .env

say "Pulling models (first time only, a few GB)"
ollama pull "$LAB_CHAT_MODEL"
ollama pull "$LAB_EMBED_MODEL"

say "Python environment"
uv venv -q --allow-existing -p 3.13 .venv
uv pip install -q -p .venv/bin/python -e ".[dev]"

say "Health check"
set -a; source .env; set +a
.venv/bin/lab doctor
say "Done. Next: make ingest-samples && make serve, then open http://127.0.0.1:8080"
