"""Command line: lab doctor | ingest | ask | agent | bench | serve | reset."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from dataclasses import asdict
from pathlib import Path

from .agent import Agent
from .bench import run_bench, write_report
from .config import Settings
from .ollama_client import OllamaClient, OllamaError
from .rag import Lab
from .store import open_store


def _lab(s: Settings) -> Lab:
    return Lab(s, OllamaClient(s), open_store(s.vector_backend, s.data_dir, s.chroma_url))


def doctor(s: Settings) -> int:
    """Check Ollama, the models and GPU offload. Exit 0 only when all is well."""
    c = OllamaClient(s)
    try:
        print(f"Ollama {c.version()} at {s.ollama_url}")
        installed = c.models()
    except OllamaError as e:
        print(f"FAIL  {e}\n      Start it with: ollama serve   (or open the Ollama app)")
        return 1
    ok = True
    for m in (s.chat_model, s.embed_model):
        present = any(i == m or i == f"{m}:latest" for i in installed)
        ok &= present
        print(
            f"{'ok  ' if present else 'FAIL'}  model {m}"
            + ("" if present else f"  ->  ollama pull {m}")
        )
    if not ok:
        return 1
    c.chat([{"role": "user", "content": "Say ok."}])  # load the chat model
    for m in c.running():
        flag = "ok  " if m["gpu_percent"] >= 100 else "WARN"
        print(f"{flag}  {m['name']}: {m['gpu_percent']}% on GPU, {m['size_gb']} GB loaded")
        if m["gpu_percent"] < 100:
            print(
                "      Part of the model is on CPU: close memory-heavy apps or pick a smaller size."
            )
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="lab", description="Private AI lab on local Ollama")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("doctor", help="check Ollama, models and GPU offload")
    pi = sub.add_parser("ingest", help="index a file or folder")
    pi.add_argument("path", type=Path)
    pa = sub.add_parser("ask", help="answer from your documents, with citations")
    pa.add_argument("question")
    pg = sub.add_parser("agent", help="run the tool-calling agent")
    pg.add_argument("question")
    pb = sub.add_parser("bench", help="measure tokens/s and write results/")
    pb.add_argument("--runs", type=int, default=1)
    pb.add_argument("--out", type=Path, default=Path("results"))
    ps = sub.add_parser("serve", help="start the API and chat page")
    ps.add_argument("--host", default="127.0.0.1")
    ps.add_argument("--port", type=int, default=8080)
    sub.add_parser("reset", help="delete the local index")
    a = p.parse_args(argv)
    s = Settings.from_env()

    try:
        if a.cmd == "doctor":
            return doctor(s)
        if a.cmd == "ingest":
            for r in _lab(s).ingest_path(a.path):
                print(f"{r['status']:>9}  {r['chunks']:>4} chunks  {r['source']}")
            return 0
        if a.cmd == "ask":
            ans = _lab(s).ask(a.question)
            print(ans.answer)
            for c in ans.citations:
                loc = f", {c.location}" if c.location else ""
                print(f"  [{c.n}] {c.source}{loc}  (score {c.score})")
            return 0
        if a.cmd == "agent":
            print(json.dumps(asdict(Agent(_lab(s)).run(a.question)), indent=2))
            return 0
        if a.cmd == "bench":
            res = run_bench(OllamaClient(s), runs=a.runs)
            path = write_report(res, a.out)
            print(f"{res['model']}: median {res['median_tokens_per_second']} tokens/s -> {path}")
            return 0
        if a.cmd == "serve":
            import uvicorn

            uvicorn.run("privatelab.api:app", host=a.host, port=a.port)
            return 0
        if a.cmd == "reset":
            if s.vector_backend == "sqlite":
                if s.data_dir.exists():
                    shutil.rmtree(s.data_dir)
            else:
                store = open_store(s.vector_backend, s.data_dir, s.chroma_url)
                for d in store.documents():
                    store.delete_document(d["doc_id"])
            print(f"index cleared ({s.vector_backend})")
            return 0
    except OllamaError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    return 1


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
