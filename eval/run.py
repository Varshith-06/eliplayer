"""Head-to-head on Elip's own picks.

For each persona:
  round 1  = exactly the jobs Elip showed, with exactly the save / pass
             decisions Elip received. (Elip also got a pass *reason* for every
             rejection and the job names in chat; our system gets neither.)
  round 2  = Elip:  what it actually showed next.
             Ours:  top-k from the job pool — every listing Elip showed in any
                    search — minus this persona's round-1 jobs. k = len(Elip r2).
  Each round-2 list is scored by the judge (eval/judge.py), which alone knows
  the persona's hidden profile.

Ablations, same features + same feedback:
  A  compensatory   weighted sum; stated requirements are big weights
  B  + stated gates stated requirements are hard (unknown = half credit)
  C  + learned gates dealbreakers learned from rejections (explaining away)
  D  + discovery    new concepts proposed from unexplained rejections   (= ours)

    python -m eval.run            # Elip head-to-head
    python -m eval.run --sim 12   # plus randomized offline simulation
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np

from eval.features import build_bank, ensure, load_table
from eval.judge import judge_all
from matcher.concepts import (Concept, dealbreaker_priors, propose_discriminating_concepts,
                              score_many, stated_constraint_concepts)
from matcher.jobs import load_pool
from matcher.model import GatedMatcher

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)


def _jload(p, default):
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else default


def _jsave(p, obj):
    p.write_text(json.dumps(obj, indent=1, ensure_ascii=False), encoding="utf-8")


class World:
    """Shared, cached state: pool, concept table, priors, stated concepts."""

    def __init__(self):
        self.pool = load_pool()
        self.jobs = {j["id"]: j for j in self.pool}
        self.bank = build_bank()
        self.table = ensure(self.bank, self.pool)
        pri_path = DATA / "priors.json"
        raw = _jload(pri_path, {})
        if not raw:
            raw = {f"{k}|{p}": v for (k, p), v in dealbreaker_priors(self.bank).items()}
            _jsave(pri_path, raw)
        self.priors = {tuple(k.split("|")): v for k, v in raw.items()}
        self.personas = json.loads((ROOT / "eval" / "personas.json").read_text(encoding="utf-8"))
        # Upstream relevance = Elip's own fit label for the job (its hybrid
        # embedding/keyword score), mapped to [-1, 1].
        fit = {"Strong fit": 1.0, "Good fit": 0.33, "Fair fit": -0.33, "Worth a look": -1.0}
        self.relevance = {j["id"]: fit.get(j.get("elip_fit"), 0.0) for j in self.pool}
        self.relevance_weight = 0.0

    def save_table(self):
        _jsave(DATA / "table.json", self.table)

    def fill(self, concepts: list[Concept]):
        """Make sure every pool job has values for these concepts."""
        missing = [j for j in self.pool if any(c.id not in self.table.get(j["id"], {}) for c in concepts)]
        if missing:
            for jid, vals in score_many(missing, concepts).items():
                self.table.setdefault(jid, {}).update(vals)
            self.save_table()

    def stated(self, persona) -> list[Concept]:
        path = DATA / "stated.json"
        cache = _jload(path, {})
        if persona["id"] not in cache:
            cs = stated_constraint_concepts(persona["stated"])
            cache[persona["id"]] = [c.__dict__ for c in cs]
            _jsave(path, cache)
        cs = [Concept(**c) for c in cache[persona["id"]]]
        self.fill(cs)
        return cs

    def discover(self, m: GatedMatcher, tag: str) -> list[Concept]:
        """Propose concepts that explain unexplained rejections; score them on
        the pool; add population priors. Cached by tag (persona/run)."""
        surprising = m.surprising_rejections()
        if len(surprising) < 2:
            return []
        liked = [self.jobs[j] for j, y in m.feedback.items() if y == 1][:6]
        rej = [self.jobs[j] for j in surprising][:8]
        new = propose_discriminating_concepts(liked, rej, m.concepts)
        for c in new:
            c.id = f"d_{c.id}"
        new = [c for c in new if c.id not in {x.id for x in m.concepts}]
        if not new:
            return []
        self.fill(new)
        self.priors.update(dealbreaker_priors(new))
        return new


def build(world: World, persona, feedback: dict[str, int], variant: str, tag: str):
    stated = world.stated(persona)
    kw = dict(priors=world.priors, relevance=world.relevance,
              relevance_weight=world.relevance_weight)
    if variant == "A":
        m = GatedMatcher(world.bank, world.table, stated, gated=False, stated_hard=False, **kw)
    elif variant == "B":
        m = GatedMatcher(world.bank, world.table, stated, gated=False, stated_hard=True, **kw)
    else:
        m = GatedMatcher(world.bank, world.table, stated, gated=True, stated_hard=True, **kw)
    for j, y in feedback.items():
        m.observe(j, bool(y))
    m.fit()
    if variant == "D":
        for _ in range(2):                    # up to two discovery rounds
            new = world.discover(m, tag)
            if not new:
                break
            m.add_concepts(new)
            m.fit()
    return m


def score_list(labels: dict, ids: list[str]) -> dict:
    rows = [labels[j] for j in ids]
    n = len(rows)
    stated_bad = sum(r["stated"] == "no" for r in rows)
    hidden_bad = sum(bool(r["violated"]) for r in rows)
    clean = sum(r["stated"] != "no" and not r["violated"] for r in rows)
    return {"n": n, "stated_violations": stated_bad, "hidden_violations": hidden_bad,
            "dealbreaker_free": clean, "would_save": sum(r["saved"] for r in rows),
            "mean_interest": round(float(np.mean([r["interest"] for r in rows])), 2) if n else None}


def is_clean(l):
    return l["stated"] != "no" and not l["violated"]


def is_trap(l):
    """Attractive (interest >= 4) but crosses a dealbreaker: exactly the job a
    weighted sum is tempted to let through."""
    return l["interest"] >= 4 and not is_clean(l)


def ranking_metrics(labels: dict, order: list[str], deep: int = 15) -> dict:
    pos = {j: i for i, j in enumerate(order)}
    clean = [j for j in order if is_clean(labels[j])]
    traps = [j for j in order if is_trap(labels[j])]
    pairs = [(c, t) for c in clean for t in traps]
    auc = sum(pos[c] < pos[t] for c, t in pairs) / len(pairs) if pairs else None
    top = order[:deep]
    return {"trap_auc": round(auc, 3) if auc is not None else None,
            f"traps_in_top{deep}": sum(is_trap(labels[j]) for j in top),
            f"dealbreakers_in_top{deep}": sum(not is_clean(labels[j]) for j in top),
            "n_traps": len(traps), "n_clean": len(clean)}


def head_to_head(world: World) -> dict:
    runs = _jload(DATA / "elip_runs.json", {})
    out = {}
    for p in world.personas:
        if p["id"] not in runs:
            continue
        r1, r2 = runs[p["id"]]["r1"], runs[p["id"]]["r2"]
        labels = judge_all(p, world.pool)
        feedback = {j: int(labels[j]["saved"]) for j in r1}
        k = len(r2)
        cand = [j["id"] for j in world.pool if j["id"] not in set(r1)]
        res = {"k": k, "round1_feedback": {"saved": sum(feedback.values()), "passed": len(feedback) - sum(feedback.values())},
               "elip": {"ids": r2, **score_list(labels, r2),
                        "traps_shown": sum(is_trap(labels[j]) for j in r2)}}
        for v in "ABCD":
            m = build(world, p, feedback, v, tag=f"h2h_{p['id']}")
            order = m.rank(cand)
            top = order[:k]
            res[v] = {"ids": top, **score_list(labels, top), **ranking_metrics(labels, order)}
            if v == "D":
                res["learned"] = m.explain()
                res["why_held_back"] = {j: m.explain_job(j) for j in r2 if m.explain_job(j)}
        out[p["id"]] = res
    return out


def simulate(world: World, seeds: int, shown: int = 8, k: int = 8, variants: str = "ABC") -> dict:
    """Randomized robustness check without Elip: random round-1 sets drawn
    from the pool, feedback from the judge, then rank the rest."""
    out = {}
    for p in world.personas:
        labels = judge_all(p, world.pool)
        ids = [j["id"] for j in world.pool]
        per = {v: [] for v in variants}
        for s in range(seeds):
            rng = random.Random(1000 + s)
            r1 = rng.sample(ids, shown)
            feedback = {j: int(labels[j]["saved"]) for j in r1}
            cand = [j for j in ids if j not in set(r1)]
            for v in variants:
                m = build(world, p, feedback, v, tag=f"sim_{p['id']}_{s}")
                order = m.rank(cand)
                per[v].append({**score_list(labels, order[:k]), **ranking_metrics(labels, order)})
        keys = ("dealbreaker_free", "would_save", "trap_auc", "traps_in_top15", "dealbreakers_in_top15")
        out[p["id"]] = {v: {key: round(float(np.mean([r[key] for r in rs if r[key] is not None])), 3)
                            for key in keys}
                        for v, rs in per.items()}
        out[p["id"]]["pool_dealbreaker_free_rate"] = round(
            sum(labels[j]["stated"] != "no" and not labels[j]["violated"] for j in ids) / len(ids), 2)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", type=int, default=0)
    ap.add_argument("--sim-variants", default="ABC")
    ap.add_argument("--h2h", type=int, default=1)
    ap.add_argument("--rel", type=float, default=1.5,
                    help="weight of upstream relevance (Elip fit label) in P_like; 0 = none")
    a = ap.parse_args()
    world = World()
    world.relevance_weight = a.rel
    tag = f"rel{a.rel:g}"
    print(f"### relevance weight = {a.rel}")
    h2h = head_to_head(world) if a.h2h else {}
    if h2h:
        _jsave(RESULTS / f"head_to_head_{tag}.json", h2h)
    for pid, r in h2h.items():
        print(f"\n== {pid}  (round 2, k={r['k']}; round-1 feedback {r['round1_feedback']})")
        for name in ("elip", "A", "B", "C", "D"):
            x = r[name]
            extra = (f"  | trap-AUC {x['trap_auc']}  traps@15 {x['traps_in_top15']}  dealbreakers@15 {x['dealbreakers_in_top15']}"
                     if name != "elip" else f"  | traps shown {x['traps_shown']}")
            print(f"  {name:5s} dealbreaker-free {x['dealbreaker_free']}/{x['n']}  stated-viol {x['stated_violations']}"
                  f"  hidden-viol {x['hidden_violations']}  would-save {x['would_save']}  interest {x['mean_interest']}{extra}")
        print("  learned:", json.dumps(r["learned"], ensure_ascii=False)[:1500])
    if a.sim:
        sim = simulate(world, a.sim, variants=a.sim_variants)
        _jsave(RESULTS / f"simulation_{tag}.json", sim)
        print("\n== simulation", json.dumps(sim, indent=1))


if __name__ == "__main__":
    main()
