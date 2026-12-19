"""Regression: the README's headline numbers come out of the committed data,
offline, from the cached LLM responses."""
import pytest

from eval import run


@pytest.fixture(scope="module")
def h2h():
    world = run.World()
    world.relevance_weight = 1.5
    return run.head_to_head(world)


def test_headline_dealbreaker_free_22_vs_14(h2h):
    assert sum(r["D"]["dealbreaker_free"] for r in h2h.values()) == 22
    assert sum(r["elip"]["dealbreaker_free"] for r in h2h.values()) == 14
    assert sum(r["D"]["n"] for r in h2h.values()) == 22


def test_headline_would_save_21_vs_9(h2h):
    assert sum(r["D"]["would_save"] for r in h2h.values()) == 21
    assert sum(r["elip"]["would_save"] for r in h2h.values()) == 9


@pytest.mark.parametrize("persona,elip,ours", [("rohan", 4, 8), ("meera", 0, 4), ("ananya", 10, 10)])
def test_per_persona_table(h2h, persona, elip, ours):
    assert h2h[persona]["elip"]["dealbreaker_free"] == elip
    assert h2h[persona]["D"]["dealbreaker_free"] == ours


def test_rohan_elip_picks_held_back_for_pay(h2h):
    reasons = [r for rs in h2h["rohan"]["why_held_back"].values() for r in rs]
    assert any("stipend" in r for r in reasons)


def test_meera_learns_a_work_arrangement_dealbreaker(h2h):
    top = h2h["meera"]["learned"]["dealbreakers"][0]["most_likely"][0]["question"].lower()
    assert "remote" in top or "on-site" in top or "hybrid" in top
