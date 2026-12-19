# eliplayer

A small layer on top of Elip's job matching. It learns each person's dealbreakers from their saves and passes, and never lets a high relevance score ("Strong fit") override them.

Tested live on Elip's own listings: **the layer's next-round picks had no dealbreakers 22 of 22 times, vs 14 of 22 for Elip.**

A one-page visual version of this is in [`page/index.html`](page/index.html) (open it in a browser).

---

## 1. Where Elip fails

Three cases from live tests on Elip:

| Case | What happened |
|---|---|
| **Stated requirements get outweighed** | Asked for a stipend of at least ₹30k. Got a ₹10k job labelled "Strong fit". After two passes marked "Pay is too low", the next round still had three more under ₹30k. |
| **Unstated dealbreakers are never learned** | Passed on 8 jobs with "Remote or on-site setup doesn't work". All 4 picks in the next round were on-site. |
| **Picks drift from what people liked** | Saved 7 AI/ML roles and asked for more like them. The next round drifted into generic software jobs: only 6 of 10 were worth saving. |

## 2. The problem

- **Scores are added, so they compensate.** A strong skills match can make up for a broken pay floor or a commute someone will never accept.
- **Saves and passes don't feed back.** Elip's chat can't see them ("send me the titles or companies you saved"), and pass reasons didn't change the next round.

## 3. The solution

Elip's search and relevance score stay as they are. The layer re-ranks the shortlist for each person:

```
score = how much they'll like it × stated requirements × learned dealbreakers
```

| Part | How it works | Fixes |
|---|---|---|
| **Stated requirements are hard** | Failing one gives zero. A listing that doesn't say (e.g. pay not listed) gives half, never a pass. No match can buy it back. | Case 1 |
| **Unstated dealbreakers are learned** | Rejections are explained by competing hypotheses ("on-site", "low pay", ...), weighed by how often people treat each as a dealbreaker. The likeliest become hard gates. | Case 2 |
| **Preferences come from saves** | Each job is described by plain-English yes/no questions ("Is it a services firm?"). Saves and passes teach what each person likes. When nothing explains a rejection, an LLM proposes new questions. | Case 3 |

Because everything is a plain-English question, the layer can always say why a job was held back, e.g. *"fails stated requirement: stipend at least ₹30k"*.

## 4. Results

Both systems got the same first-round jobs and the same saves and passes. Elip also got a reason for every pass; the layer didn't.

| Persona | What they wanted | Elip: picks with no dealbreaker | Layer | Elip: worth saving | Layer |
|---|---|---|---|---|---|
| Rohan | stated: stipend ≥ ₹30k | 4/8 | **8/8** | 3/8 | **8/8** |
| Meera | never said she needs remote | 0/4 | **4/4** | 0/4 | **4/4** |
| Ananya | never said "no services firms" | 10/10 | 10/10 | 6/10 | **9/10** |
| **Total** | | **14/22** | **22/22** | **9/22** | **21/22** |

### How much of this is the gating itself?

I compared the same model with and without gates, over 12 random first rounds per persona:

| Persona | Measure | Weighted sum | With gates |
|---|---|---|---|
| Meera | dealbreaker-free picks in top 8 | 6.0 | **7.1** |
| Rohan | chance a clean job ranks above a tempting bad one | 0.91 | **0.93** |
| Ananya | chance a clean job ranks above a tempting bad one | 0.81 | **0.85** |

- **Learning from feedback is most of the win.** Even the plain weighted-sum version beat Elip.
- **Gates add more wherever a high relevance score pulls a dealbreaker job up.** Without a relevance score, the two versions score about the same. So the gates belong on top of Elip's score, not instead of it.

## How it was tested

- **Jobs:** 90 real listings, all shown by Elip.
- **Job seekers:** 3 simulated personas. Each typed a request to Elip and also had hidden dealbreakers they never stated (see [`eval/personas.json`](eval/personas.json)).
- **Judge:** an LLM plays each persona and decides save or pass. It's the only part that sees the hidden dealbreakers.
- **Protocol:** each persona ran two rounds on Elip (request, save/pass every pick, ask for more). The layer got the same round-1 jobs and decisions, then ranked the 90-job pool for round 2.

## Limits

- Small: 3 personas, one live feedback round each.
- The layer re-ranks a 90-job pool, while Elip searches its full index.
- On one hidden dealbreaker (services firms), Elip also got it right.
- The judge, and how common each dealbreaker is, come from an LLM rather than real users.

## Run it

Needs Python 3.10+ and `numpy` (`pip install -r requirements.txt`). All LLM responses are cached in `cache/`, so re-running the results is free and offline:

```
python -m eval.run --rel 1.5                    # Elip head-to-head
python -m eval.run --rel 1.5 --h2h 0 --sim 12   # randomized simulation
```

Tests (38, about 2 seconds, no LLM calls):

```
pip install pytest
python -m pytest
```

They check the core claims on small hand-built cases (a stated requirement can't be outweighed, an unstated dealbreaker gets learned, one coincidence doesn't become a rule), the plumbing with the LLM faked, and that the headline numbers above still come out of the committed data.

New LLM calls (e.g. after adding jobs) go through the `claude` CLI; see `matcher/llm.py`.

## What's where

| Path | What it is |
|---|---|
| `matcher/model.py` | The layer: preference model, stated gates, learned dealbreakers |
| `matcher/concepts.py` | Plain-English job questions: proposing, scoring, discovering new ones |
| `eval/run.py` | Head-to-head against Elip, ablations, simulation |
| `eval/judge.py` | The LLM judge that plays each persona |
| `eval/personas.json` | The three personas, stated and hidden |
| `data/` | The 90 listings, job scores, judge labels, Elip's picks per round |
| `results/` | Output of every run |
| `tests/` | Model, plumbing and headline-result tests |
| `page/index.html` | One-page visual report |
