SHELL := /bin/bash
VENV  := .venv/bin
ENV   := set -a; [ -f .env ] && source .env; set +a;

.PHONY: setup doctor gpu ingest-samples ingest serve ask agent bench test lint up up-chroma down reset

setup:            ## one-time setup on an Apple Silicon Mac
	./scripts/setup-macos.sh

doctor:           ## Ollama reachable, models present, model fully on GPU
	@$(ENV) $(VENV)/lab doctor

gpu:              ## the raw `ollama ps` view
	@$(ENV) ./scripts/gpu-check.sh

ingest-samples:   ## index the fictional sample documents
	@$(ENV) $(VENV)/lab ingest sample-docs

ingest:           ## index your own folder: make ingest DIR=~/Documents/notes
	@$(ENV) $(VENV)/lab ingest "$(DIR)"

serve:            ## API and chat page on http://127.0.0.1:8080
	@$(ENV) $(VENV)/lab serve

ask:              ## make ask Q="How long are prompts kept?"
	@$(ENV) $(VENV)/lab ask "$(Q)"

agent:            ## make agent Q="What is 60% of the capital budget?"
	@$(ENV) $(VENV)/lab agent "$(Q)"

bench:            ## measure tokens/s on this Mac, writes results/
	@$(ENV) $(VENV)/lab bench --runs 2

test:             ## unit tests, no model needed
	$(VENV)/pytest -q --cov=privatelab

lint:
	$(VENV)/ruff check src tests && $(VENV)/ruff format --check src tests

up:               ## API in Docker, Ollama native on the Mac
	docker compose up -d --build

up-chroma:        ## same, with Chroma as the vector store
	LAB_VECTOR_BACKEND=chroma docker compose --profile chroma up -d --build

down:
	docker compose --profile chroma down

reset:            ## delete the local index
	@$(ENV) $(VENV)/lab reset
