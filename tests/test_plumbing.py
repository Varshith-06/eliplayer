"""LLM wrapper, concept scoring, job pool, judge and metrics, with the LLM faked."""
import json

import pytest

from eval import judge as judge_mod
from eval.run import is_clean, is_trap, ranking_metrics, score_list
from matcher import concepts as concepts_mod
from matcher import jobs as jobs_mod
from matcher import llm
from matcher.concepts import Concept

# ---------------------------------------------------------------- llm wrapper

def test_parse_json_handles_fences_prose_and_lists():
    assert llm.parse_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert llm.parse_json('Sure! Here you go: {"a": [1, 2]} hope that helps') == {"a": [1, 2]}
    assert llm.parse_json("[1, 2, 3]") == [1, 2, 3]
    with pytest.raises(ValueError):
        llm.parse_json("no json here")


def test_complete_serves_from_cache_without_calling_cli(tmp_path, monkeypatch):
    monkeypatch.setattr(llm, "CACHE_DIR", tmp_path)
    (tmp_path / f"{llm._key('hello', 'sonnet')}.txt").write_text("cached!", encoding="utf-8")
    assert llm.complete("hello", "sonnet") == "cached!"   # conftest makes any CLI call fail


def test_complete_explains_missing_cli(tmp_path, monkeypatch):
    monkeypatch.setattr(llm, "CACHE_DIR", tmp_path)
    monkeypatch.setattr(llm.shutil, "which", lambda name: None)
    with pytest.raises(RuntimeError, match="not found"):
        llm.complete("uncached prompt")


def test_complete_json_retries_after_bad_output(monkeypatch):
    replies = iter(["not json", '{"ok": true}'])
    monkeypatch.setattr(llm, "complete", lambda prompt, model=None: next(replies))
    assert llm.complete_json("x") == {"ok": True}


# ------------------------------------------------------------------- concepts

C = [Concept("remote", "Is it remote?"), Concept("pay", "Is pay listed?")]
JOB = {"id": "j1", "title": "ML Intern", "company": "Acme", "location": "Pune",
       "work": "Remote", "type": "Internship", "pay": "Not listed", "description": "x"}


def test_score_job_clamps_and_defaults_bad_values(monkeypatch):
    monkeypatch.setattr(llm, "complete_json", lambda p: {"remote": 7, "pay": "maybe"})
    assert concepts_mod.score_job(JOB, C) == {"remote": 1.0, "pay": 0.5}


def test_score_many_fills_missing_jobs_with_unknown(monkeypatch):
    monkeypatch.setattr(llm, "complete_json", lambda p: {"j1": {"remote": 1, "pay": 0}})
    jobs = [JOB, dict(JOB, id="j2")]
    out = concepts_mod.score_many(jobs, C)
    assert out["j1"] == {"remote": 1.0, "pay": 0.0}
    assert out["j2"] == {"remote": 0.5, "pay": 0.5}


def test_dealbreaker_priors_are_clamped(monkeypatch):
    monkeypatch.setattr(llm, "complete_json", lambda p: {"remote": {"yes_db": 0.9, "no_db": 0}})
    pri = concepts_mod.dealbreaker_priors(C)
    assert pri[("remote", "avoid")] == 0.5 and pri[("remote", "require")] == 0.005
    assert pri[("pay", "avoid")] == 0.03          # missing -> default


# ------------------------------------------------------------------- job pool

def rec(company="Acme", title="ML Intern", location="Pune"):
    return {"company": company, "title": title, "location": location}


def test_job_id_is_stable_and_case_insensitive():
    assert jobs_mod.job_id(rec()) == jobs_mod.job_id(rec(company="ACME", title="ml intern"))
    assert jobs_mod.job_id(rec()) != jobs_mod.job_id(rec(location="Delhi"))


def test_add_records_dedups_and_tracks_sources(tmp_path, monkeypatch):
    monkeypatch.setattr(jobs_mod, "DATA", tmp_path)
    monkeypatch.setattr(jobs_mod, "POOL", tmp_path / "jobs.json")
    jobs_mod.add_records([rec(), rec(company="Beta")], "round1")
    jobs_mod.add_records([rec()], "round2")
    pool = jobs_mod.load_pool()
    assert len(pool) == 2
    acme = next(j for j in pool if j["company"] == "Acme")
    assert acme["sources"] == ["round1", "round2"]


# ---------------------------------------------------------------------- judge

PERSONA = {"id": "p", "stated": "remote only",
           "hidden": {"dealbreakers": ["no services firms"], "preferences": ["LLM work"]}}


@pytest.mark.parametrize("reply,saved", [
    ({"stated": "yes", "violated": [], "interest": 4}, True),
    ({"stated": "unknown", "violated": [], "interest": 3}, True),
    ({"stated": "no", "violated": [], "interest": 5}, False),        # breaks stated
    ({"stated": "yes", "violated": ["D0"], "interest": 5}, False),   # hidden dealbreaker
    ({"stated": "yes", "violated": [], "interest": 2}, False),       # not interesting
])
def test_judge_save_rule(tmp_path, monkeypatch, reply, saved):
    monkeypatch.setattr(judge_mod, "CACHE", tmp_path / "judgements.json")
    monkeypatch.setattr(llm, "complete_json", lambda p: dict(reply))
    out = judge_mod.judge_all(PERSONA, [JOB])
    assert out["j1"]["saved"] is saved
    assert json.loads((tmp_path / "judgements.json").read_text())["p|j1"]["saved"] is saved


def test_judge_prompt_never_reaches_the_matcher():
    """The hidden profile appears only in the judge's prompt."""
    assert "no services firms" in judge_mod._prompt(PERSONA, JOB)


# -------------------------------------------------------------------- metrics

L = {
    "clean": {"stated": "yes", "violated": [], "interest": 4, "saved": True},
    "trap": {"stated": "no", "violated": [], "interest": 5, "saved": False},
    "meh_bad": {"stated": "yes", "violated": ["D0"], "interest": 2, "saved": False},
}


def test_clean_and_trap_definitions():
    assert is_clean(L["clean"]) and not is_trap(L["clean"])
    assert is_trap(L["trap"])
    assert not is_clean(L["meh_bad"]) and not is_trap(L["meh_bad"])   # bad but not tempting


def test_score_list_counts():
    s = score_list(L, ["clean", "trap", "meh_bad"])
    assert (s["n"], s["dealbreaker_free"], s["stated_violations"], s["hidden_violations"], s["would_save"]) == (3, 1, 1, 1, 1)


def test_trap_auc_is_1_when_clean_ranks_first_and_0_when_reversed():
    assert ranking_metrics(L, ["clean", "trap", "meh_bad"])["trap_auc"] == 1.0
    assert ranking_metrics(L, ["trap", "clean", "meh_bad"])["trap_auc"] == 0.0
