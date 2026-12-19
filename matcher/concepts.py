"""Concept layer: an LLM turns free-text jobs into interpretable yes/no features.

A *concept* is a plain-English yes/no question about a job ("Is the employer an IT
services / consulting firm?"). Every job gets a value per concept:
    1.0 = yes, 0.0 = no, 0.5 = the listing doesn't say (unknown).

Unknown is kept explicit on purpose: "pay not listed" must not be treated as
"pay is fine" when pay is someone's dealbreaker.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from . import llm


@dataclass
class Concept:
    id: str
    question: str
    source: str = "bank"          # bank | discovered | stated
    meta: dict = field(default_factory=dict)


def job_brief(job: dict, long: bool = False) -> str:
    parts = [f"{job['title']} at {job['company']} — {job.get('location', '')} "
             f"({job.get('work', '?')}, {job.get('type', '?')}); pay: {job.get('pay', 'Not listed')}",
             job.get("description", "")]
    if long:
        for k in ("duties", "screens", "skills"):
            if job.get(k):
                parts.append(f"{k}: " + "; ".join(job[k]))
    return "\n".join(p for p in parts if p)


# ---------------------------------------------------------------- proposal

def propose_concepts(jobs: list[dict], n: int = 30) -> list[Concept]:
    """Generic concept bank: attributes job seekers commonly care about,
    grounded in what actually varies across *these* listings. Knows nothing
    about any particular user."""
    briefs = "\n\n".join(f"[{j['id']}] {job_brief(j)}" for j in jobs)
    prompt = f"""You are designing interpretable features for a job-matching system.
Below are job listings. Propose {n} yes/no questions about a job that
(a) a candidate might plausibly like or dislike, and
(b) actually VARY across these listings (not true for all or none).
Cover different aspects: employer type and industry, nature of the work,
tech area, work arrangement, schedule/commitment, pay, seniority/requirements,
company stage, domain. Each question must be answerable from a listing.
Make each question a single atomic attribute (no "and"/"or" combos).

Listings:
{briefs}

Reply with ONLY JSON: [{{"id": "short_snake_case_id", "question": "Is ...?"}}, ...]"""
    out = llm.complete_json(prompt)
    return [Concept(c["id"], c["question"], "bank") for c in out]


def propose_discriminating_concepts(liked: list[dict], surprising: list[dict],
                                    existing: list[Concept], n: int = 4) -> list[Concept]:
    """The discovery step. Given jobs a person saved and jobs they rejected even
    though the model expected them to like them, ask for NEW concepts that
    separate the two groups. This is how unpredicted preferences enter."""
    fmt = lambda js: "\n\n".join(f"- {job_brief(j, long=True)}" for j in js) or "(none)"
    have = "\n".join(f"- {c.question}" for c in existing)
    prompt = f"""A job seeker reviewed job listings.

They SAVED these:
{fmt(liked)}

They REJECTED these, even though on skills and role these looked like good matches:
{fmt(surprising)}

Hypothesize what the rejected listings have in common that the saved ones
lack (or vice versa). Propose up to {n} NEW yes/no questions about a job that
would separate the rejected from the saved. Each must be a single, atomic,
generalizable attribute answerable from any listing (not a company name).
Do not repeat these existing questions:
{have}

Reply with ONLY JSON: [{{"id": "short_snake_case_id", "question": "Is ...?", "rationale": "..."}}]"""
    out = llm.complete_json(prompt)
    return [Concept(c["id"], c["question"], "discovered", {"rationale": c.get("rationale", "")})
            for c in out]


def stated_constraint_concepts(statement: str) -> list[Concept]:
    """Turn what the person said ("Hyderabad only, stipend over 30k") into
    concepts that must be TRUE for an acceptable job."""
    prompt = f"""A job seeker stated their requirements: "{statement}"

Convert each hard requirement into a yes/no question about a job that must be
answered YES for the job to be acceptable. One atomic requirement per question.
If a requirement lists alternatives (e.g. "Bengaluru or remote"), keep them in one question.

Reply with ONLY JSON: [{{"id": "short_snake_case_id", "question": "Is ...?"}}]"""
    out = llm.complete_json(prompt)
    return [Concept("stated_" + c["id"], c["question"], "stated") for c in out]


def dealbreaker_priors(concepts: list[Concept]) -> dict[tuple[str, str], float]:
    """Population prior: how often a job seeker treats each answer as an
    absolute dealbreaker. Stand-in for statistics we'd learn from real users
    at scale (the hierarchical / population level of the model)."""
    qs = "\n".join(f"{c.id}: {c.question}" for c in concepts)
    prompt = f"""For early-career tech job seekers (students / new grads looking for internships),
estimate for each question the fraction of candidates for whom the answer is an
ABSOLUTE dealbreaker (they would reject a job regardless of everything else):
- "yes_db": fraction who reject any job where the answer is YES
- "no_db":  fraction who reject any job where the answer is NO
Be realistic: most attributes are dealbreakers for few people (0.01-0.05);
common ones (work arrangement, pay floor, location, company type) can reach 0.1-0.3.

Questions:
{qs}

Reply with ONLY JSON: {{"<id>": {{"yes_db": x, "no_db": y}}, ...}}"""
    out = llm.complete_json(prompt)
    pri = {}
    for c in concepts:
        row = out.get(c.id, {})
        pri[(c.id, "avoid")] = float(min(0.5, max(0.005, row.get("yes_db", 0.03))))
        pri[(c.id, "require")] = float(min(0.5, max(0.005, row.get("no_db", 0.03))))
    return pri


# ----------------------------------------------------------------- scoring

def score_job(job: dict, concepts: list[Concept]) -> dict[str, float]:
    qs = "\n".join(f"{c.id}: {c.question}" for c in concepts)
    prompt = f"""Answer each question about this job listing.
Use 1 for yes, 0 for no, and 0.5 ONLY if the listing genuinely does not say
and it can't be reasonably inferred (e.g. pay not listed).

Listing:
{job_brief(job, long=True)}

Questions:
{qs}

Reply with ONLY JSON mapping id -> 0 | 0.5 | 1."""
    out = llm.complete_json(prompt)
    vals = {}
    for c in concepts:
        v = out.get(c.id, 0.5)
        try:
            v = float(v)
        except (TypeError, ValueError):
            v = 0.5
        vals[c.id] = min(1.0, max(0.0, v))
    return vals


def score_many(jobs: list[dict], concepts: list[Concept], per_call: int = 12) -> dict[str, dict[str, float]]:
    """Few concepts x many jobs (used for freshly discovered concepts):
    several listings per call."""
    qs = "\n".join(f"{c.id}: {c.question}" for c in concepts)

    def one(batch):
        listings = "\n\n".join(f"[{j['id']}]\n{job_brief(j, long=True)}" for j in batch)
        prompt = f"""Answer each question for each job listing below.
Use 1 for yes, 0 for no, and 0.5 ONLY if the listing genuinely does not say
and it can't be reasonably inferred.

Questions:
{qs}

Listings:
{listings}

Reply with ONLY JSON: {{"<listing id>": {{"<question id>": 0 | 0.5 | 1, ...}}, ...}}"""
        out = llm.complete_json(prompt)
        res = {}
        for j in batch:
            row = out.get(j["id"], {})
            res[j["id"]] = {c.id: min(1.0, max(0.0, float(row.get(c.id, 0.5)) if isinstance(row.get(c.id, 0.5), (int, float)) else 0.5))
                            for c in concepts}
        return res

    batches = [jobs[i:i + per_call] for i in range(0, len(jobs), per_call)]
    table: dict[str, dict[str, float]] = {}
    for part in llm.map_parallel(one, batches):
        table.update(part)
    return table


def score_jobs(jobs: list[dict], concepts: list[Concept], chunk: int = 25) -> dict[str, dict[str, float]]:
    """Returns {job_id: {concept_id: value}}. Concepts are sent in chunks so
    each call stays small; results are cached per (job, concept chunk)."""
    chunks = [concepts[i:i + chunk] for i in range(0, len(concepts), chunk)]
    tasks = [(j, ch) for j in jobs for ch in chunks]
    results = llm.map_parallel(lambda t: (t[0]["id"], score_job(*t)), tasks)
    table: dict[str, dict[str, float]] = {j["id"]: {} for j in jobs}
    for jid, vals in results:
        table[jid].update(vals)
    return table
