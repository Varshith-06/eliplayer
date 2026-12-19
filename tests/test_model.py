"""The layer's core claims, on small hand-built examples."""
import numpy as np

from matcher.concepts import Concept
from matcher.model import Gate, GatedMatcher, fit_logreg

REMOTE = Concept("remote", "Is the role remote?")
LLM = Concept("llm", "Does the role involve LLMs?")
SERVICES = Concept("services", "Is the employer a services firm?")
QUIRK = Concept("quirk", "Does the listing mention a free gym?")
PAY = Concept("stated_pay", "Is the stipend at least 30k a month?", "stated")
BANK = [REMOTE, LLM, SERVICES, QUIRK]


def job(remote=0, llm=0, services=0, quirk=0, pay=1):
    return {"remote": remote, "llm": llm, "services": services, "quirk": quirk, "stated_pay": pay}


# ------------------------------------------------------------ stated requirements

def test_stated_requirement_cannot_be_outweighed():
    """The Rohan case: a 'Strong fit' that pays too little must not win."""
    table = {"strong_but_underpaid": job(llm=1, pay=0), "weak_but_ok": job(pay=1)}
    rel = {"strong_but_underpaid": 1.0, "weak_but_ok": -1.0}
    kw = dict(relevance=rel, relevance_weight=5.0)

    weighted_sum = GatedMatcher(BANK, table, [PAY], gated=False, stated_hard=False, **kw).fit()
    layer = GatedMatcher(BANK, table, [PAY], **kw).fit()

    assert weighted_sum.rank(table)[0] == "strong_but_underpaid"   # compensation happens
    assert layer.rank(table)[0] == "weak_but_ok"                   # the layer prevents it
    assert layer.score("strong_but_underpaid") == 0.0


def test_unknown_stated_value_gets_half_credit_not_a_pass():
    table = {"confirmed": job(pay=1), "not_listed": job(pay=0.5), "fails": job(pay=0)}
    m = GatedMatcher(BANK, table, [PAY]).fit()
    assert m.gate("confirmed") == 1.0
    assert m.gate("not_listed") == 0.5
    assert m.gate("fails") == 0.0
    assert m.rank(table) == ["confirmed", "not_listed", "fails"]


def test_explain_job_names_the_failed_requirement():
    table = {"a": job(pay=0), "b": job(pay=0.5)}
    m = GatedMatcher(BANK, table, [PAY]).fit()
    assert any("fails stated requirement" in r for r in m.explain_job("a"))
    assert any("unconfirmed stated requirement" in r for r in m.explain_job("b"))


# --------------------------------------------------------- learned dealbreakers

def meera_like_feedback():
    """Saves are all remote; rejections are all on-site, even LLM-heavy ones
    the person would otherwise like."""
    table, fb = {}, {}
    for i in range(4):
        table[f"saved{i}"] = job(remote=1, llm=i % 2, services=0)
        fb[f"saved{i}"] = 1
    for i in range(6):
        table[f"rejected{i}"] = job(remote=0, llm=1, services=i % 2)
        fb[f"rejected{i}"] = 0
    return table, fb


def build(table, fb, **kw):
    m = GatedMatcher(BANK, table, [], priors={("remote", "require"): 0.2}, **kw)
    for j, y in fb.items():
        m.observe(j, y)
    return m.fit()


def test_learns_unstated_dealbreaker_from_rejections():
    table, fb = meera_like_feedback()
    m = build(table, fb)
    assert m.gates, "expected a learned dealbreaker"
    c, pol, _ = m.gates[0].members[0]
    assert (c.id, pol) == ("remote", "require")
    assert m.gates[0].mass > 0.5


def test_learned_dealbreaker_resists_high_relevance():
    """A new on-site job with top relevance vs a remote job with low relevance.
    The weighted sum lets relevance win; the layer doesn't."""
    table, fb = meera_like_feedback()
    table["onsite_strong_fit"] = job(remote=0, llm=1)
    table["remote_weak_fit"] = job(remote=1, llm=0)
    rel = {"onsite_strong_fit": 1.0, "remote_weak_fit": -1.0}
    kw = dict(relevance=rel, relevance_weight=1.5)
    new = ["onsite_strong_fit", "remote_weak_fit"]

    assert build(table, fb, gated=False, **kw).rank(new)[0] == "onsite_strong_fit"
    assert build(table, fb, **kw).rank(new)[0] == "remote_weak_fit"


def test_one_coincidence_is_not_a_dealbreaker():
    """One rejected services firm among many saves isn't enough evidence."""
    table = {f"s{i}": job(remote=1, llm=1, services=0) for i in range(5)}
    table["r0"] = job(remote=1, llm=1, services=1)
    m = GatedMatcher(BANK, table, [])
    for j in table:
        m.observe(j, j.startswith("s"))
    m.fit()
    assert m.gates == []


def test_explaining_away_prefers_the_plausible_hypothesis():
    """Rejections share two attributes the data can't separate. The population
    prior decides: 'needs remote' (common) beats 'hates free gyms' (rare)."""
    table, fb = {}, {}
    for i in range(4):
        table[f"s{i}"], fb[f"s{i}"] = job(remote=1, quirk=0), 1
        table[f"r{i}"], fb[f"r{i}"] = job(remote=0, quirk=1), 0
    m = GatedMatcher(BANK, table, [], priors={("remote", "require"): 0.2, ("quirk", "avoid"): 0.01})
    for j, y in fb.items():
        m.observe(j, y)
    m.fit()
    post = {(c.id, pol): p for c, pol, p in m.gates[0].members}
    assert post[("remote", "require")] > 10 * post[("quirk", "avoid")]


def test_rejections_explained_by_stated_requirements_are_not_reused():
    """Low-pay rejections are already explained by the stated pay floor, so
    they must not also invent an extra dealbreaker."""
    table = {f"s{i}": job(remote=1, llm=1, pay=1) for i in range(4)}
    for i in range(4):
        table[f"r{i}"] = job(remote=1, llm=1, services=1, pay=0)
    m = GatedMatcher(BANK, table, [PAY])
    for j in table:
        m.observe(j, j.startswith("s"))
    m.fit()
    assert m.gates == []


def test_weighted_sum_variant_never_learns_gates():
    table, fb = meera_like_feedback()
    assert build(table, fb, gated=False).gates == []


# ------------------------------------------------------------------ plumbing

def test_no_feedback_is_fine():
    table = {"a": job(remote=1), "b": job()}
    m = GatedMatcher(BANK, table, []).fit()
    assert m.gates == [] and set(m.rank(table)) == {"a", "b"}


def test_rank_excludes_jobs_already_seen():
    table, fb = meera_like_feedback()
    table["new"] = job(remote=1)
    m = build(table, fb)
    assert m.rank(table) == ["new"]


def test_gate_hit_is_posterior_weighted_and_capped():
    g = Gate([(REMOTE, "require", 0.5), (QUIRK, "avoid", 0.3)])
    assert g.hit({"remote": 0, "quirk": 1}) == 0.8
    assert g.hit({"remote": 1, "quirk": 0}) == 0.0
    assert g.hit({"remote": 0.5, "quirk": 0.5}) == 0.4
    assert Gate([(REMOTE, "require", 0.9), (QUIRK, "avoid", 0.9)]).hit({"remote": 0, "quirk": 1}) == 1.0


def test_fit_logreg_is_stable_on_tiny_and_one_class_data():
    X = np.array([[0.5, -0.5], [0.5, 0.5]])
    for y in (np.array([0.0, 0.0]), np.array([1.0, 1.0]), np.array([1.0, 0.0])):
        b, w = fit_logreg(X, y)
        assert np.isfinite(b) and np.all(np.isfinite(w))
    b, _ = fit_logreg(X, np.array([0.0, 0.0]))
    assert b < 0
