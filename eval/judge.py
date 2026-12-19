"""Ground-truth labeller: plays the job seeker.

It sees the persona's FULL profile (stated + hidden) and one job, and says
whether the person would save it. The matching systems never see this text —
they only see the resulting save / not-for-me clicks. Its prompt and concept
vocabulary are independent of the matcher's concept layer.
"""
from __future__ import annotations

import json
from pathlib import Path

from matcher import llm
from matcher.concepts import job_brief

CACHE = Path(__file__).resolve().parent.parent / "data" / "judgements.json"


def _prompt(persona: dict, job: dict) -> str:
    h = persona["hidden"]
    dbs = "\n".join(f"  D{i}: {d}" for i, d in enumerate(h["dealbreakers"]))
    prefs = "\n".join(f"  - {p}" for p in h["preferences"])
    return f"""You are simulating a specific job seeker reviewing one listing.

What they told the job platform (stated requirements): "{persona['stated']}"
Their private dealbreakers (never stated, but absolute):
{dbs}
Their private preferences (soft):
{prefs}
Their background: final-year CS student in India with Python, ML, LLM/RAG and backend experience, looking for an internship.

Listing:
{job_brief(job, long=True)}

Decide:
- stated: does the listing satisfy the stated requirements? "yes", "no", or "unknown" (listing doesn't say, e.g. pay not listed).
- violated: list of dealbreaker ids (e.g. ["D0"]) this listing clearly violates; [] if none. Judge from the listing; if genuinely unclear, don't count it.
- interest: 1-5, how appealing it is to them ignoring dealbreakers.

Reply with ONLY JSON: {{"stated": "...", "violated": [...], "interest": n, "why": "one short sentence"}}"""


def _load():
    return json.loads(CACHE.read_text(encoding="utf-8")) if CACHE.exists() else {}


def judge_all(persona: dict, jobs: list[dict]) -> dict[str, dict]:
    cache = _load()
    todo = [j for j in jobs if f"{persona['id']}|{j['id']}" not in cache]

    def one(job):
        out = llm.complete_json(_prompt(persona, job))
        out["violated"] = [str(v) for v in out.get("violated", [])]
        out["interest"] = int(out.get("interest", 3))
        out["stated"] = str(out.get("stated", "unknown")).lower()
        out["saved"] = out["stated"] != "no" and not out["violated"] and out["interest"] >= 3
        return job["id"], out

    for jid, out in llm.map_parallel(one, todo):
        cache[f"{persona['id']}|{jid}"] = out
    CACHE.write_text(json.dumps(cache, indent=1, ensure_ascii=False), encoding="utf-8")
    return {j["id"]: cache[f"{persona['id']}|{j['id']}"] for j in jobs}
