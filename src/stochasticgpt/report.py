"""Summarise the interaction log into a list of things to improve (``stochasticgpt report``)."""

from __future__ import annotations

import re
import statistics
import textwrap
from collections import Counter

from .ingest import SourceFile, document_order
from .tutor import WEAK_MATCH_SCORE

# Top retrieval score below which a question is listed under "weak retrieval", for review. Scores
# depend on the embedding model. Measured with nvidia/nemotron-3.5-embed-1b on the course textbook:
# specific questions that found the right passage scored about 0.28-0.63; short questions such as
# "explain chapter 8" scored 0.24-0.32 even when retrieval was right; off-target retrievals seen
# while debugging scored 0.13-0.23. The tutor uses the same value to warn the model (tutor.py).
# Tune the report's cutoff with `stochasticgpt report --weak-score`.
DEFAULT_WEAK_SCORE = WEAK_MATCH_SCORE

# Phrases a model uses when the excerpts did not contain the answer. A heuristic: it can miss
# some answers and flag others, so the report labels the section as such.
_NOT_FOUND = re.compile(
    r"\b(do|does|did)\s?n[o']t\s(contain|cover|include|mention|provide|address|discuss|explain)\b"
    r"|\b(don't|do not|does not|doesn't) have (any )?(information|material)\b"
    r"|\b(there is|there's|i have|i found|contains?) no (relevant )?(material|information)\b"
    r"|\bnot (covered|mentioned|addressed|discussed) (in|by) the\b"
    r"|\bcould(n'?t| not) find\b"
    r"|\b(cannot|can't|unable to) answer\b"
    r"|\b(outside|beyond|not part of) (of )?(the|this) course\b"
    r"|\b(isn't|is not|aren't|are not) covered\b"
    r"|\boutside (of )?(my|the|this) scope\b"
    r"|\b(cannot|can't) help with (that|this)\b",
    re.IGNORECASE,
)


def says_material_missing(answer: str) -> bool:
    """True when an answer's wording says the course material did not cover the question."""
    return bool(_NOT_FOUND.search(answer.replace("\u2019", "'")))  # curly apostrophes too


def _latest_feedback(records: list[dict]) -> dict[str, dict]:
    """interaction id -> {"rating", "comment"}, keeping the last rating and last comment given."""
    feedback: dict[str, dict] = {}
    for r in records:
        if r.get("type") != "feedback":
            continue
        entry = feedback.setdefault(r["interaction_id"], {"rating": None, "comment": ""})
        entry["rating"] = r.get("rating")
        if r.get("comment"):
            entry["comment"] = r["comment"]
    return feedback


def _top(record: dict) -> dict | None:
    return record["sources"][0] if record.get("sources") else None


def _where(source: dict | None) -> str:
    if not source:
        return "nothing retrieved"
    heading = (
        f"Chapter {source['chapter']}: {source['title']}"
        if source.get("chapter") is not None
        else source.get("title") or source["source"]
    )
    return f"{heading} p.{source['page']}"


def _short(text: str, width: int = 90) -> str:
    return textwrap.shorten(" ".join(text.split()), width=width, placeholder=" ...")


def _rewritten(record: dict) -> bool:
    query = record.get("search_query") or ""
    return bool(query) and query.strip() != record["question"].strip()


def _asked(record: dict, width: int = 90) -> str:
    """The question, plus what it was searched as when a follow-up was rewritten."""
    text = _short(record["question"], width)
    if _rewritten(record):
        text += f"  (searched as: {_short(record['search_query'], width)})"
    return text


def build_report(
    records: list[dict],
    *,
    weak_score: float = DEFAULT_WEAK_SCORE,
    limit: int = 10,
    documents: list[SourceFile] | None = None,
) -> str:
    """Render the report as plain text. ``documents`` (from the index manifest) enables the
    "never retrieved" check."""
    interactions = [r for r in records if r.get("type") == "interaction"]
    if not interactions:
        return "The interaction log is empty: ask the tutor some questions first."
    feedback = _latest_feedback(records)
    out: list[str] = []

    def section(title: str) -> None:
        out.append(f"\n{title}\n{'-' * len(title)}")

    # Overview
    outcomes = Counter(r.get("outcome", "answered") for r in interactions)
    interfaces = Counter(r.get("interface", "?") for r in interactions)
    totals = [r.get("retrieval_ms", 0) + r.get("answer_ms", 0) for r in interactions]
    stamps = sorted(r.get("timestamp", "") for r in interactions)
    section("Overview")
    out.append(
        f"{len(interactions)} questions ("
        + ", ".join(f"{n} {k}" for k, n in sorted(interfaces.items()))
        + f") in {len({r.get('session_id') for r in interactions})} session(s), "
        f"{stamps[0][:10]} to {stamps[-1][:10]}"
    )
    out.append("Outcomes: " + ", ".join(f"{k} {outcomes[k]}" for k in sorted(outcomes)))
    followups = [r for r in interactions if r.get("history_turns")]
    if followups:
        out.append(
            f"{len(followups)} asked with earlier turns as context; "
            f"{sum(_rewritten(r) for r in followups)} rewritten for search"
        )
    if len(totals) >= 2:
        p90 = statistics.quantiles(totals, n=10)[-1]
        out.append(
            f"Response time: median {statistics.median(totals) / 1000:.1f}s, "
            f"90th percentile {p90 / 1000:.1f}s"
        )

    # Feedback
    rated = {i: f for i, f in feedback.items() if f["rating"] in ("up", "down")}
    section("Feedback")
    ups = sum(f["rating"] == "up" for f in rated.values())
    out.append(f"{ups} thumbs up, {len(rated) - ups} thumbs down")
    by_id = {r["id"]: r for r in interactions}
    downs = [(by_id[i], f) for i, f in rated.items() if f["rating"] == "down" and i in by_id]
    for record, f in downs[-limit:]:
        out.append(f"  - {_asked(record)}")
        out.append(f"      top source: {_where(_top(record))}")
        if f["comment"]:
            out.append(f"      comment: {_short(f['comment'])}")

    # Weak retrieval
    weak = sorted(
        (r for r in interactions if _top(r) and _top(r)["score"] < weak_score),
        key=lambda r: _top(r)["score"],
    )
    section(f"Weak retrieval (best excerpt scored below {weak_score:.2f})")
    out.append(
        f"{len(weak)} question(s). Either the material is not in the index, or retrieval missed "
        "it: check whether the course covers the topic."
    )
    for r in weak[:limit]:
        out.append(f"  {_top(r)['score']:.2f}  {_asked(r)}  [{_where(_top(r))}]")

    # Answers that said the excerpts were not enough
    not_found = [
        r
        for r in interactions
        if r.get("outcome") == "no_context" or says_material_missing(r.get("answer", ""))
    ]
    section("Answers saying the material was missing (detected by wording, may be incomplete)")
    out.append(f"{len(not_found)} answer(s)")
    for r in not_found[-limit:]:
        out.append(f"  - {_asked(r)}  [{_where(_top(r))}]")

    # Errors, empty and interrupted replies
    problems = [
        r for r in interactions if r.get("outcome") in ("error", "empty_reply", "interrupted")
    ]
    section("Errors, empty and interrupted replies")
    out.append(f"{len(problems)} question(s)")
    details = {
        "empty_reply": "model returned no text",
        "interrupted": "answer cut off before it finished (page reloaded or left?)",
    }
    for r in problems[-limit:]:
        detail = r.get("error") or details.get(r.get("outcome"), "")
        out.append(f"  - {r.get('outcome')}: {_short(r['question'], 60)}: {_short(detail, 80)}")

    # Chapter usage
    section("Where the best excerpt came from")
    usage = Counter(_where(_top(r)).rsplit(" p.", 1)[0] for r in interactions if _top(r))
    for heading, count in usage.most_common():
        out.append(f"  {count:4d}  {heading}")
    if documents:
        retrieved = {s["source"] for r in interactions for s in r.get("sources", [])}
        never = [
            d.heading or d.file
            for d in sorted(documents, key=document_order)
            if d.file not in retrieved
        ]
        if never:
            out.append("Never retrieved for any question: " + "; ".join(never))

    return "\n".join(out).lstrip("\n") + "\n"
