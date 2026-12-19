"""Keeps data/concepts.json (concept bank) and data/table.json (job x concept
values) in sync with the job pool. Safe to re-run: only missing cells are scored."""
from __future__ import annotations

import json
import sys
from pathlib import Path

from matcher.concepts import Concept, propose_concepts, score_jobs
from matcher.jobs import load_pool

DATA = Path(__file__).resolve().parent.parent / "data"
CONCEPTS, TABLE = DATA / "concepts.json", DATA / "table.json"


def load_concepts() -> list[Concept]:
    if not CONCEPTS.exists():
        return []
    return [Concept(**c) for c in json.loads(CONCEPTS.read_text(encoding="utf-8"))]


def save_concepts(cs: list[Concept]):
    CONCEPTS.write_text(json.dumps([c.__dict__ for c in cs], indent=1, ensure_ascii=False), encoding="utf-8")


def load_table() -> dict:
    return json.loads(TABLE.read_text(encoding="utf-8")) if TABLE.exists() else {}


def ensure(concepts: list[Concept], jobs: list[dict]) -> dict:
    """Score every (job, concept) cell that's missing; returns the full table."""
    table = load_table()
    todo_jobs = [j for j in jobs if any(c.id not in table.get(j["id"], {}) for c in concepts)]
    if todo_jobs:
        # score per job only the concepts it lacks (grouped by identical lack-set)
        groups: dict[tuple, list[dict]] = {}
        for j in todo_jobs:
            missing = tuple(c.id for c in concepts if c.id not in table.get(j["id"], {}))
            groups.setdefault(missing, []).append(j)
        for missing, js in groups.items():
            cs = [c for c in concepts if c.id in missing]
            new = score_jobs(js, cs)
            for jid, vals in new.items():
                table.setdefault(jid, {}).update(vals)
        TABLE.write_text(json.dumps(table, indent=1), encoding="utf-8")
    return table


def build_bank(n: int = 30) -> list[Concept]:
    cs = load_concepts()
    if not cs:
        cs = propose_concepts(load_pool(), n=n)
        save_concepts(cs)
    return cs


if __name__ == "__main__":
    cs = build_bank()
    print(f"{len(cs)} concepts")
    for c in cs:
        print(" -", c.id, ":", c.question)
    pool = load_pool()
    t = ensure(cs, pool)
    print(f"scored {len(t)} jobs", file=sys.stderr)
