"""Job pool: listings collected from Elip's job-detail panels.

Records are parsed in the browser (see eval/browser_snippets.js) into
{company, location, elip_fit, title, description, pay, work, type, elip_take,
 duties, screens, perks, skills} and merged here into data/jobs.json.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "data"
POOL = DATA / "jobs.json"


def job_id(rec: dict) -> str:
    key = f"{rec['company']}|{rec['title']}|{rec['location']}".lower()
    return hashlib.sha1(key.encode()).hexdigest()[:10]


def load_pool() -> list[dict]:
    return json.loads(POOL.read_text(encoding="utf-8")) if POOL.exists() else []


def add_records(records: list[dict], source: str) -> list[dict]:
    """Merge records into the pool (dedup by company+title+location).
    Returns the records with ids, in input order."""
    pool = load_pool()
    have = {j["id"] for j in pool}
    out = []
    for rec in records:
        rec = dict(rec, id=job_id(rec))
        rec.setdefault("sources", [])
        out.append(rec)
        if rec["id"] not in have:
            rec["sources"] = [source]
            pool.append(rec)
            have.add(rec["id"])
        else:
            for j in pool:
                if j["id"] == rec["id"] and source not in j.setdefault("sources", []):
                    j["sources"].append(source)
    DATA.mkdir(exist_ok=True)
    POOL.write_text(json.dumps(pool, indent=1, ensure_ascii=False), encoding="utf-8")
    return out
