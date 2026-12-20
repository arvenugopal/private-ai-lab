#!/usr/bin/env bash
# Load the chat model, then show how much of it sits on the GPU (Metal on a Mac).
set -euo pipefail
model="${LAB_CHAT_MODEL:-qwen3:8b}"
ollama run "$model" --think=false "Reply with: ready" >/dev/null
ollama ps
echo
echo "PROCESSOR should read 100% GPU. A CPU/GPU split means the model does not fit:"
echo "close memory-heavy apps or set LAB_CHAT_MODEL=qwen3:4b."
