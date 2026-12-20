"""Measure the local model on this machine and write a dated results file.

Numbers come from Ollama's own timers (load, prompt eval, eval), so they reflect the
runtime, not Python overhead. Nothing is sent anywhere.
"""

from __future__ import annotations

import platform
import statistics
import subprocess
from datetime import date
from pathlib import Path

from .ollama_client import OllamaClient

PROMPTS = [
    "Explain in three sentences what a VPC peering connection is.",
    "Write a Python function that checks whether a string is a valid IPv4 address.",
    "List five risks of running an LLM inside a bank's private network, one line each.",
]


def _sysctl(key: str) -> str:
    try:
        return subprocess.run(
            ["sysctl", "-n", key], capture_output=True, text=True, timeout=5, check=True
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def machine_info() -> dict[str, str]:
    info = {"os": f"{platform.system()} {platform.release()}", "arch": platform.machine()}
    chip = _sysctl("machdep.cpu.brand_string")
    mem = _sysctl("hw.memsize")
    if chip:
        info["chip"] = chip
    if mem.isdigit():
        info["memory_gb"] = str(round(int(mem) / 2**30))
    return info


def run_bench(client: OllamaClient, runs: int = 1) -> dict:
    client.chat([{"role": "user", "content": "Say ready."}])  # warm-up: load weights once
    rows = []
    for prompt in PROMPTS:
        for _ in range(runs):
            r = client.chat([{"role": "user", "content": prompt}], temperature=0.0)
            rows.append(
                {
                    "prompt": prompt[:48],
                    "output_tokens": r.output_tokens,
                    "tokens_per_second": round(r.tokens_per_second, 1),
                    "total_seconds": round(r.total_seconds, 2),
                }
            )
    tps = [r["tokens_per_second"] for r in rows if r["tokens_per_second"]]
    return {
        "model": client.s.chat_model,
        "machine": machine_info(),
        "loaded": client.running(),
        "median_tokens_per_second": round(statistics.median(tps), 1) if tps else 0.0,
        "rows": rows,
    }


def write_report(result: dict, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    safe_model = result["model"].replace(":", "-").replace("/", "-")
    path = out_dir / f"bench-{safe_model}-{date.today().isoformat()}.md"
    m = result["machine"]
    gpu = ", ".join(
        f"{x['name']} {x['gpu_percent']}% GPU, {x['size_gb']} GB" for x in result["loaded"]
    )
    lines = [
        f"# Benchmark: {result['model']} ({date.today().isoformat()})",
        "",
        f"- Machine: {m.get('chip', m['arch'])}, {m.get('memory_gb', '?')} GB, {m['os']}",
        f"- Loaded: {gpu or 'not reported'}",
        f"- Median generation speed: **{result['median_tokens_per_second']} tokens/s**",
        "",
        "| Prompt | Output tokens | Tokens/s | Total s |",
        "|---|---:|---:|---:|",
    ]
    lines += [
        "| {prompt}… | {output_tokens} | {tokens_per_second} | {total_seconds} |".format(**r)
        for r in result["rows"]
    ]
    path.write_text("\n".join(lines) + "\n")
    return path
