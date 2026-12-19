"""Tiny LLM wrapper around the local `claude` CLI (headless), with a disk cache.

Every prompt's response is cached by hash, so re-running experiments is free and
deterministic. Calls can run in parallel threads.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

CACHE_DIR = Path(__file__).resolve().parent.parent / "cache" / "llm"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

DEFAULT_MODEL = os.environ.get("MATCHER_MODEL", "sonnet")


def _key(prompt: str, model: str) -> str:
    return hashlib.sha256(f"{model}\n{prompt}".encode()).hexdigest()[:24]


def complete(prompt: str, model: str = DEFAULT_MODEL, timeout: int = 300) -> str:
    path = CACHE_DIR / f"{_key(prompt, model)}.txt"
    if path.exists():
        return path.read_text(encoding="utf-8")
    exe = shutil.which("claude")
    if exe is None:
        raise RuntimeError("`claude` CLI not found on PATH (needed only for uncached LLM calls)")
    # No tools, no MCP servers: the model can only return text, so instructions
    # hidden in a job listing can't make it do anything. Prompt goes via stdin.
    cmd = [
        exe, "-p", "--model", model, "--tools", "", "--strict-mcp-config",
        "--no-session-persistence", "--output-format", "json",
    ]
    proc = subprocess.run(cmd, input=prompt, capture_output=True, text=True,
                          encoding="utf-8", timeout=timeout)
    if proc.returncode != 0:
        raise RuntimeError(f"claude CLI failed: {proc.stderr[:500]}")
    out = json.loads(proc.stdout)
    if out.get("is_error"):
        raise RuntimeError(f"claude CLI error: {out.get('result')}")
    text = out["result"]
    path.write_text(text, encoding="utf-8")
    return text


def complete_json(prompt: str, model: str = DEFAULT_MODEL, retries: int = 2):
    """Ask for JSON; tolerate code fences / prose around it."""
    last = None
    for attempt in range(retries + 1):
        p = prompt if attempt == 0 else prompt + f"\n\n(Attempt {attempt + 1}: reply with ONLY valid JSON.)"
        text = complete(p, model)
        try:
            return parse_json(text)
        except ValueError as e:
            last = e
    raise last


def parse_json(text: str):
    text = text.strip()
    m = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    if m:
        text = m.group(1).strip()
    for opener, closer in (("{", "}"), ("[", "]")):
        i, j = text.find(opener), text.rfind(closer)
        if i != -1 and j > i:
            try:
                return json.loads(text[i:j + 1])
            except json.JSONDecodeError:
                continue
    raise ValueError(f"no JSON in LLM output: {text[:300]}")


def map_parallel(fn, items, workers: int = 10):
    with ThreadPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(fn, items))
