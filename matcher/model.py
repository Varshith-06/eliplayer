"""Gated preference model: preferences trade off, dealbreakers don't.

    score(job) = P_like(job) x stated_gate(job) x learned_gate(job)

P_like        compensatory part. Logistic regression over concept features,
              fit per person from save / not-for-me feedback (MAP, Gaussian
              prior). Things here trade off against each other.
stated_gate   what the person said they require is hard: the product of the
              concept values, so "fails" -> 0 and "listing doesn't say" -> 0.5.
              A strong match elsewhere cannot buy that back.
learned_gate  dealbreakers the person never stated, inferred from rejections.

How learned dealbreakers are inferred (explaining away)
------------------------------------------------------
Hypothesis space for one dealbreaker: {none} U {H_k,pol : "attribute k (yes
or no) is an absolute dealbreaker"} over every concept, bank or discovered.

    P(H_k | data)  ~  prior_k  x  P(feedback | H_k)
    P(none | data) ~  1        x  P(feedback | compensatory model only)

Under H_k, jobs with the attribute are saved with prob eps (~never); all
other jobs follow the compensatory model's leave-one-out predictions, so a
job's own label never explains itself. prior_k is the population rate at
which people treat that attribute as a dealbreaker.

Rejected jobs usually share several attributes ("on-site", "not remote",
"not hybrid"...). The data can't separate those, so they split the posterior,
and the population prior arbitrates ("on-site" beats "not part-time"). We
don't need to pick one: the posterior PREDICTIVE for a new job is

    P(job hits the dealbreaker) = sum_k P(H_k | data) * has_k(job)

An on-site job matches every competing hypothesis and is blocked hard; a
remote job matches few and passes. Rejections explained by stated
requirements are removed first. After one dealbreaker is found, the
rejections it explains are removed and we look for another (up to 3).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .concepts import Concept


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def fit_logreg(X: np.ndarray, y: np.ndarray, prior_var: float = 1.0,
               bias_prior: float = 0.0, bias_var: float = 1.0, iters: int = 100):
    """MAP logistic regression by Newton's method. Works with 1 class / tiny n.
    The bias prior (mean 0 => "they'll like about half of what matches their
    request") keeps a few rejections from being blamed on bad luck overall."""
    n, d = X.shape
    Xb = np.hstack([np.ones((n, 1)), X])
    w = np.zeros(d + 1)
    w[0] = bias_prior
    prec = np.full(d + 1, 1.0 / prior_var)
    prec[0] = 1.0 / bias_var
    mu = np.zeros(d + 1)
    mu[0] = bias_prior
    for _ in range(iters):
        p = _sigmoid(Xb @ w)
        g = Xb.T @ (p - y) + prec * (w - mu)
        H = (Xb * (p * (1 - p))[:, None]).T @ Xb + np.diag(prec)
        step = np.linalg.solve(H, g)
        w -= step
        if np.abs(step).max() < 1e-6:
            break
    return w[0], w[1:]


@dataclass
class Gate:
    """One learned dealbreaker, as a posterior mixture over the concepts that
    could be it: [(concept, polarity, posterior), ...]."""
    members: list = field(default_factory=list)
    evidence: int = 0          # rejections it explains

    @property
    def mass(self) -> float:
        return float(sum(p for _, _, p in self.members))

    def hit(self, row: dict) -> float:
        """P(this job hits the dealbreaker)."""
        s = 0.0
        for c, pol, p in self.members:
            v = row.get(c.id, 0.5)
            s += p * (v if pol == "avoid" else 1 - v)
        return min(1.0, s)


class GatedMatcher:
    """Per-person matcher. Feed it concepts + feedback; it ranks jobs."""

    def __init__(self, concepts: list[Concept], table: dict[str, dict[str, float]],
                 stated: list[Concept] | None = None, *, gated: bool = True,
                 stated_hard: bool = True, prior_db: float = 0.03, eps: float = 0.03,
                 prior_var: float = 1.0, stated_weight: float = 2.0,
                 priors: dict | None = None, min_mass: float = 0.3,
                 relevance: dict | None = None, relevance_weight: float = 0.0):
        self.concepts = list(concepts)
        self.table = table
        self.stated = list(stated or [])
        self.gated = gated                # False => no learned dealbreakers
        self.stated_hard = stated_hard    # False => stated reqs are just big weights
        self.prior_db, self.eps, self.prior_var = prior_db, eps, prior_var
        self.stated_weight = stated_weight
        self.priors = priors or {}        # (concept_id, polarity) -> population P(dealbreaker)
        self.min_mass = min_mass
        # resume-job relevance from an upstream matcher (embeddings/keywords);
        # in [-1, 1]. Shared by every variant — it's what can "compensate".
        self.relevance = relevance or {}
        self.relevance_weight = relevance_weight
        self.feedback: dict[str, int] = {}
        self.gates: list[Gate] = []
        self.b, self.w = 0.0, np.zeros(len(self.concepts))

    # --------------------------------------------------------------- data
    def x(self, job_id: str) -> np.ndarray:
        row = self.table[job_id]
        return np.array([row.get(c.id, 0.5) for c in self.concepts])

    def add_concepts(self, new: list[Concept]):
        have = {c.id for c in self.concepts}
        self.concepts += [c for c in new if c.id not in have]

    def observe(self, job_id: str, saved: bool):
        self.feedback[job_id] = int(saved)

    # -------------------------------------------------------------- learn
    def fit(self):
        ids = list(self.feedback)
        self.gates = []
        if not ids:
            self.b, self.w = 0.0, np.zeros(len(self.concepts))
            return self
        X = np.array([self.x(j) for j in ids]) - 0.5      # centre: unknown = 0
        y = np.array([self.feedback[j] for j in ids], dtype=float)
        self.b, self.w = fit_logreg(X, y, prior_var=self.prior_var)
        if self.gated:
            pre = np.array([1 - self.stated_gate(j) for j in ids])   # already explained
            self.gates = self._fit_gates(X, y, pre)
        return self

    def _loo(self, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        n = len(y)
        if n == 1:
            return np.array([0.5])
        p = np.empty(n)
        for i in range(n):
            m = np.arange(n) != i
            b, w = fit_logreg(X[m], y[m], prior_var=self.prior_var)
            p[i] = _sigmoid(b + X[i] @ w)
        return np.clip(p, 0.02, 0.98)

    def _fit_gates(self, X, y, blocked, max_gates: int = 3) -> list[Gate]:
        """`blocked[r]` = prob. feedback job r is already ruled out (by stated
        requirements, then by each accepted gate). Accepted gates are folded
        into the baseline, so a further gate must explain something new."""
        p0 = self._loo(X, y)
        raw = X + 0.5
        blocked = blocked.copy()
        gates: list[Gate] = []

        def loglik(block):
            p = (1 - block) * p0 + block * self.eps
            return np.sum(y * np.log(p) + (1 - y) * np.log(1 - p))

        for _ in range(max_gates):
            ll_none = loglik(blocked)
            hyps = []
            for k, c in enumerate(self.concepts):
                for pol in ("avoid", "require"):
                    has = raw[:, k] if pol == "avoid" else 1 - raw[:, k]
                    has = np.where(has >= 0.75, 1.0, 0.0)
                    if not ((has > 0) & (y == 0) & (blocked < 0.5)).any():
                        continue            # must explain an unexplained rejection
                    ll = loglik(1 - (1 - blocked) * (1 - has))
                    prior = self.priors.get((c.id, pol), self.prior_db)
                    hyps.append((np.log(prior) + ll, c, pol, k))
            if not hyps:
                break
            s = np.array([h[0] for h in hyps] + [ll_none])
            post = np.exp(s - s.max())
            post /= post.sum()
            if 1 - post[-1] < self.min_mass:
                break
            order = np.argsort(-post[:-1])
            members = [(hyps[i][1], hyps[i][2], float(post[i])) for i in order if post[i] > 1e-3]
            g = Gate(members)
            cols = {c.id: self._idx(c.id) for c, _, _ in members}
            hit = np.array([g.hit({cid: float(raw[r, k]) for cid, k in cols.items()})
                            for r in range(len(y))])
            g.evidence = int(((hit >= 0.5) & (y == 0) & (blocked < 0.5)).sum())
            gates.append(g)
            blocked = 1 - (1 - blocked) * (1 - hit)
        return gates

    def _idx(self, cid: str) -> int:
        for i, c in enumerate(self.concepts):
            if c.id == cid:
                return i
        raise KeyError(cid)

    # -------------------------------------------------------------- score
    def p_like(self, job_id: str) -> float:
        z = self.b + (self.x(job_id) - 0.5) @ self.w
        z += self.relevance_weight * self.relevance.get(job_id, 0.0)
        if not self.stated_hard:     # baseline: stated reqs are just weights
            for c in self.stated:
                z += self.stated_weight * (self.table[job_id].get(c.id, 0.5) - 0.5) * 2
        return float(_sigmoid(z))

    def stated_gate(self, job_id: str) -> float:
        if not self.stated_hard:
            return 1.0
        g, row = 1.0, self.table[job_id]
        for c in self.stated:
            g *= row.get(c.id, 0.5)
        return g

    def gate(self, job_id: str) -> float:
        g = self.stated_gate(job_id)
        row = self.table[job_id]
        for gt in self.gates:
            g *= 1 - gt.hit(row)
        return g

    def score(self, job_id: str) -> float:
        return self.p_like(job_id) * self.gate(job_id)

    def rank(self, job_ids, exclude=()) -> list[str]:
        ex = set(exclude) | set(self.feedback)
        return sorted((j for j in job_ids if j not in ex), key=lambda j: -self.score(j))

    # -------------------------------------------------------- diagnostics
    def surprising_rejections(self) -> list[str]:
        """Rejected jobs that met everything the person asked for and that no
        learned dealbreaker explains. These drive concept discovery."""
        return [j for j, y in self.feedback.items() if y == 0 and self.gate(j) > 0.5]

    def explain(self, top: int = 6) -> dict:
        order = np.argsort(-np.abs(self.w))[:top]
        return {
            "dealbreakers": [
                {"p_dealbreaker": round(g.mass, 2), "explains_rejections": g.evidence,
                 "most_likely": [{"question": c.question, "polarity": pol, "source": c.source,
                                  "p": round(p, 2)} for c, pol, p in g.members[:4]]}
                for g in self.gates],
            "preferences": [
                {"question": self.concepts[k].question, "source": self.concepts[k].source,
                 "weight": round(float(self.w[k]), 2)}
                for k in order if abs(self.w[k]) > 0.15],
            "stated": [c.question for c in self.stated],
        }

    def explain_job(self, job_id: str) -> list[str]:
        """Why a job is held back (non-empty only if a gate bites)."""
        row, why = self.table[job_id], []
        if self.stated_hard:
            for c in self.stated:
                v = row.get(c.id, 0.5)
                if v < 1:
                    why.append(f"{'unconfirmed' if v == 0.5 else 'fails'} stated requirement: {c.question}")
        for g in self.gates:
            h = g.hit(row)
            if h >= 0.3:
                c, pol, _ = g.members[0]
                why.append(f"likely dealbreaker (p={h:.2f}), e.g. {pol}: {c.question}")
        return why
