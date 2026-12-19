"""Score all pool jobs on the concept bank and judge them for every persona."""
import json
from pathlib import Path
from eval.features import build_bank, ensure
from eval.judge import judge_all
from matcher.jobs import load_pool

pool = load_pool()
print("pool", len(pool), flush=True)
ensure(build_bank(), pool)
print("features done", flush=True)
for p in json.loads(Path("eval/personas.json").read_text(encoding="utf-8")):
    labels = judge_all(p, pool)
    print(p["id"], "judged; saveable:", sum(l["saved"] for l in labels.values()), "/", len(labels), flush=True)
