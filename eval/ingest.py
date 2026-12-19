"""Ingest a batch of Elip picks from the clipboard (copied by the browser
snippet), add to the pool, record it as a persona's round, and print what the
simulated person would do with each pick.

    python -m eval.ingest <persona_id> <round: r1|r2>
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from eval.judge import judge_all
from matcher.jobs import add_records

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "data" / "elip_runs.json"


def clipboard() -> str:
    return subprocess.run(["powershell", "-NoProfile", "-Command", "Get-Clipboard -Raw"],
                          capture_output=True, text=True, encoding="utf-8").stdout


def main(pid: str, rnd: str):
    recs = json.loads(clipboard())
    raw = ROOT / "data" / "raw" / f"elip_{pid}_{rnd}.json"
    raw.write_text(json.dumps(recs, indent=1, ensure_ascii=False), encoding="utf-8")
    jobs = add_records(recs, f"elip_{pid}_{rnd}")
    persona = next(p for p in json.loads((ROOT / "eval" / "personas.json").read_text(encoding="utf-8"))
                   if p["id"] == pid)
    labels = judge_all(persona, jobs)
    runs = json.loads(RUNS.read_text(encoding="utf-8")) if RUNS.exists() else {}
    runs.setdefault(pid, {})[rnd] = [j["id"] for j in jobs]
    RUNS.write_text(json.dumps(runs, indent=1), encoding="utf-8")
    for n, j in enumerate(jobs, 1):
        l = labels[j["id"]]
        act = "SAVE      " if l["saved"] else "NOT FOR ME"
        print(f"{n}. {act} {j['company']} — {j['title']} ({j['work']}, {j['pay']}) "
              f"[stated={l['stated']} violated={l['violated']} interest={l['interest']}] {l.get('why', '')}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
