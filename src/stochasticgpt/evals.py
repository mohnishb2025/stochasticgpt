"""Evaluate the tutor on a fixed set of labelled questions (``stochasticgpt eval``).

A case file (``evals/cases.jsonl``) holds one JSON object per line::

    {"id": "littles-law", "kind": "single", "question": "What is Little's law?",
     "expect_chapters": [8]}

Kinds:

- ``single``: a topic question; ``expect_chapters`` lists the chapter(s) the answer is in.
- ``chapter``: a question that names chapters ("summarise chapter 10").
- ``followup``: asked after ``history`` (a list of {"question", "answer"} turns).
- ``contents``: about what the course contains; ``must_mention`` lists required phrases, else the
  answer must name every indexed chapter.
- ``out_of_scope``: not in the course; the answer should say so.

For every case the runner records retrieval scores (did the expected chapters come back?) and,
unless ``retrieval_only``, the answer, deterministic checks on it, and optionally a judge model's
scores. Results are summarised overall and per kind, and saved as JSON so runs can be compared.
"""

from __future__ import annotations

import hashlib
import json
import re
import statistics
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

from . import __version__
from .interactions import source_record
from .report import says_material_missing
from .tutor import EMPTY_REPLY_ANSWER, NO_CONTEXT_ANSWER, Turn, Tutor, _text, source_label
from .vectorstore import Hit

KINDS = ("single", "chapter", "followup", "contents", "out_of_scope")
IN_SCOPE = ("single", "chapter", "followup")


class EvalCaseError(ValueError):
    pass


@dataclass(frozen=True)
class EvalCase:
    id: str
    question: str
    kind: str = "single"
    expect_chapters: tuple[int, ...] = ()
    history: tuple[Turn, ...] = ()
    must_mention: tuple[str, ...] = ()
    note: str = ""


def load_cases(path: Path) -> list[EvalCase]:
    """Read and validate a case file. Errors name the line and say what is wrong."""
    cases: list[EvalCase] = []
    seen: set[str] = set()
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        where = f"{path}:{number}"
        try:
            data = json.loads(line)
        except json.JSONDecodeError as exc:
            raise EvalCaseError(f"{where}: not valid JSON ({exc.msg})") from None
        unknown = set(data) - {
            "id",
            "kind",
            "question",
            "expect_chapters",
            "history",
            "must_mention",
            "note",
        }
        if unknown:
            raise EvalCaseError(f"{where}: unknown field(s) {sorted(unknown)}")
        case_id, question = data.get("id"), data.get("question")
        if not case_id or not question:
            raise EvalCaseError(f"{where}: 'id' and 'question' are required")
        if case_id in seen:
            raise EvalCaseError(f"{where}: duplicate id {case_id!r}")
        kind = data.get("kind", "single")
        if kind not in KINDS:
            raise EvalCaseError(f"{where}: kind must be one of {', '.join(KINDS)}")
        chapters = data.get("expect_chapters")
        if kind in IN_SCOPE and not chapters:
            raise EvalCaseError(
                f"{where}: {kind} case {case_id!r} needs 'expect_chapters' (label it first)"
            )
        if kind not in IN_SCOPE and chapters:
            raise EvalCaseError(f"{where}: {kind} cases must not have 'expect_chapters'")
        history = data.get("history") or []
        if kind == "followup" and not history:
            raise EvalCaseError(f"{where}: followup case {case_id!r} needs 'history'")
        if kind != "followup" and history:
            raise EvalCaseError(f"{where}: only followup cases have 'history'")
        seen.add(case_id)
        cases.append(
            EvalCase(
                id=case_id,
                question=question,
                kind=kind,
                expect_chapters=tuple(int(c) for c in chapters or ()),
                history=tuple(Turn(t["question"], t["answer"]) for t in history),
                must_mention=tuple(data.get("must_mention") or ()),
                note=data.get("note", ""),
            )
        )
    if not cases:
        raise EvalCaseError(f"{path}: no cases")
    return cases


def cases_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ---------------------------------------------------------------------------------------------
# Scoring


def retrieval_scores(hits: list[Hit], expected: tuple[int, ...]) -> dict:
    """hit: an expected chapter is among the hits; precision: share of hits from expected
    chapters; reciprocal_rank: 1/rank of the first such hit (0 if none)."""
    if not expected:
        return {}
    wanted = set(expected)
    matches = [h.chunk.chapter in wanted for h in hits]
    first = next((rank for rank, ok in enumerate(matches, start=1) if ok), None)
    return {
        "hit": any(matches),
        "precision": sum(matches) / len(hits) if hits else 0.0,
        "reciprocal_rank": 1 / first if first else 0.0,
    }


_CITATION = re.compile(r"\[(\d{1,2})\]")


def answer_checks(case: EvalCase, answer: str, n_hits: int, contents: str) -> dict[str, bool]:
    """Deterministic pass/fail checks on an answer. Which checks apply depends on the kind."""
    text = answer.strip()
    cited = {int(n) for n in _CITATION.findall(text)}
    checks = {
        "not_empty": bool(text) and text not in (EMPTY_REPLY_ANSWER, NO_CONTEXT_ANSWER),
        "valid_citations": all(1 <= n <= n_hits for n in cited),
        "no_label_list": not text.startswith("[1]"),
    }
    if case.kind in IN_SCOPE:
        checks["cites_excerpts"] = bool(cited)
    if case.kind == "out_of_scope":
        checks["says_not_covered"] = says_material_missing(text)
    if case.must_mention:
        checks["mentions_required"] = all(m.lower() in text.lower() for m in case.must_mention)
    elif case.kind == "contents":
        titles = [line.removeprefix("- ") for line in contents.splitlines() if line.strip()]
        checks["mentions_required"] = all(
            title.split(": ", 1)[-1].lower() in text.lower() for title in titles
        )
    return checks


JUDGE_PROMPT = """\
You grade answers from a tutor for an introductory stochastic processes course. The tutor must \
answer only from the numbered course excerpts it was given, plus the list of course chapters \
(which it may use for questions about what the course contains).

Score the answer from 1 (bad) to 5 (excellent) on:
- grounded: every factual or mathematical claim is supported by the excerpts or the chapter \
list (5 = fully supported; 1 = mostly unsupported or contradicted). Facts from general \
knowledge that are not in the excerpts count as unsupported.
- answers_question: it addresses what was asked.
- clarity: it explains step by step, clearly, for a college student.
Also report declined: true if the answer says the excerpts do not contain the needed material.

Reply with JSON only, inside <json></json>, for example:
<json>{"grounded": 4, "answers_question": 5, "clarity": 4, "declined": false, \
"comment": "one short sentence"}</json>
"""

JUDGE_FIELDS = ("grounded", "answers_question", "clarity")
_JSON_TAG = re.compile(r"<json>(.*?)</json>", re.DOTALL | re.IGNORECASE)


def judge_messages(case: EvalCase, hits: list[Hit], answer: str, contents: str = "") -> list:
    excerpts = (
        "\n\n".join(f"{source_label(n, h)}\n{h.chunk.text}" for n, h in enumerate(hits, start=1))
        or "(no excerpts were retrieved)"
    )
    history = "".join(f"Student: {t.question}\nTutor: {t.answer}\n" for t in case.history)
    user = (
        (f"Course chapters:\n{contents}\n\n" if contents else "")
        + (f"Earlier conversation:\n{history}\n" if history else "")
        + f"Question: {case.question}\n\nCourse excerpts:\n{excerpts}\n\n"
        + f"Answer to grade:\n{answer}"
    )
    return [SystemMessage(content=JUDGE_PROMPT), HumanMessage(content=user)]


def parse_judgement(reply: str) -> dict:
    """The judge's scores, or {"error": ...} when the reply cannot be used."""
    match = _JSON_TAG.search(reply)
    raw = match.group(1) if match else reply.strip()
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        return {"error": "judge reply was not JSON"}
    if not isinstance(data, dict):
        return {"error": "judge reply was not a JSON object"}
    scores = {}
    for key in JUDGE_FIELDS:
        value = data.get(key)
        if not isinstance(value, (int, float)) or not 1 <= value <= 5:
            return {"error": f"judge gave no valid {key!r} score"}
        scores[key] = float(value)
    scores["declined"] = bool(data.get("declined", False))
    scores["comment"] = str(data.get("comment", ""))[:300]
    return scores


# ---------------------------------------------------------------------------------------------
# Running


@dataclass
class CaseResult:
    id: str
    kind: str
    question: str
    run: int = 1
    search_query: str = ""
    sources: list[dict] = field(default_factory=list)
    retrieval: dict = field(default_factory=dict)
    answer: str | None = None
    checks: dict[str, bool] = field(default_factory=dict)
    judge: dict | None = None
    latency_ms: int = 0
    error: str | None = None


def _with_retries(call: Callable, attempts: int = 3, wait: float = 5.0):
    """Retry on HTTP 429 (free-tier rate limit), waiting 5 s, then 10 s."""
    for attempt in range(attempts):
        try:
            return call()
        except Exception as exc:
            if "[429]" not in str(exc) or attempt == attempts - 1:
                raise
            time.sleep(wait * (2**attempt))
    raise AssertionError("unreachable")


def run_case(
    tutor: Tutor,
    case: EvalCase,
    *,
    judge: BaseChatModel | None = None,
    retrieval_only: bool = False,
    run: int = 1,
) -> CaseResult:
    result = CaseResult(id=case.id, kind=case.kind, question=case.question, run=run)
    history = list(case.history)
    start = time.perf_counter()
    try:
        result.search_query = _with_retries(lambda: tutor.rewrite(case.question, history))
        hits = _with_retries(lambda: tutor.retrieve(case.question, result.search_query))
        result.sources = [source_record(rank, hit) for rank, hit in enumerate(hits, start=1)]
        result.retrieval = retrieval_scores(hits, case.expect_chapters)
        if not retrieval_only:
            answer = _with_retries(lambda: "".join(tutor.stream(case.question, hits, history)))
            result.answer = answer
            result.checks = answer_checks(case, answer, len(hits), tutor.contents)
            if judge is not None:
                messages = judge_messages(case, hits, answer, tutor.contents)
                reply = _with_retries(lambda: judge.invoke(messages))
                result.judge = parse_judgement(_text(reply.content))
                _apply_judge_decline(result)
    except Exception as exc:  # one failing case must not stop the run
        result.error = str(exc)[:300]
    result.latency_ms = int((time.perf_counter() - start) * 1000)
    return result


def _mean(values: list[float]) -> float | None:
    return round(statistics.fmean(values), 3) if values else None


def summarize(results: list[CaseResult]) -> dict:
    """Overall and per-kind averages. Rates are fractions (0-1); judge scores are 1-5."""

    def block(rs: list[CaseResult]) -> dict:
        ok = [r for r in rs if r.error is None]
        retrieval = [r.retrieval for r in ok if r.retrieval]
        check_names = sorted({name for r in ok for name in r.checks})
        judged = [r.judge for r in ok if r.judge and "error" not in r.judge]
        latencies = [r.latency_ms for r in ok]
        return {
            "cases": len(rs),
            "errors": len(rs) - len(ok),
            "retrieval_hit": _mean([float(x["hit"]) for x in retrieval]),
            "retrieval_precision": _mean([x["precision"] for x in retrieval]),
            "retrieval_mrr": _mean([x["reciprocal_rank"] for x in retrieval]),
            "checks": {
                name: _mean([float(r.checks[name]) for r in ok if name in r.checks])
                for name in check_names
            },
            "judge": {key: _mean([j[key] for j in judged]) for key in JUDGE_FIELDS}
            if judged
            else {},
            "judge_errors": sum(1 for r in ok if r.judge and "error" in r.judge),
            "latency_median_s": round(statistics.median(latencies) / 1000, 1)
            if latencies
            else None,
        }

    by_kind = {kind: block([r for r in results if r.kind == kind]) for kind in KINDS}
    return {"overall": block(results), "by_kind": {k: v for k, v in by_kind.items() if v["cases"]}}


def _fmt(value, baseline=None, pct=False) -> str:
    if value is None:
        return "-"
    text = f"{value * 100:.0f}%" if pct else f"{value:.2f}"
    if baseline is not None:
        delta = value - baseline
        if abs(delta) >= 0.005:
            text += f" ({'+' if delta > 0 else ''}{delta * 100:.0f})" if pct else f" ({delta:+.2f})"
    return text


def render_summary(summary: dict, meta: dict, baseline: dict | None = None) -> str:
    """Plain-text table. With ``baseline`` (another run's summary), changes are shown in
    brackets: percentage points for rates, points for judge scores."""
    lines = [
        f"Chat model: {meta['chat_model']}   embedding model: {meta['embedding_model']}   "
        f"judge: {meta.get('judge_model') or 'off'}",
        f"{meta['cases']} cases x {meta['repeat']} run(s), top_k {meta['top_k']}, "
        f"thinking {meta['thinking']}",
        "",
    ]
    base_kinds = (baseline or {}).get("by_kind", {})
    rows = [("overall", summary["overall"], (baseline or {}).get("overall"))] + [
        (kind, block, base_kinds.get(kind)) for kind, block in summary["by_kind"].items()
    ]
    checks = sorted({name for _, block, _ in rows for name in block["checks"]})
    header = ["", "n", "err", "ret.hit", "ret.prec", "MRR"] + checks + ["judge g/a/c", "median s"]
    table = [header]
    for name, block, base in rows:
        base = base or {}
        judge = block["judge"]
        table.append(
            [
                name,
                str(block["cases"]),
                str(block["errors"]),
                _fmt(block["retrieval_hit"], base.get("retrieval_hit"), pct=True),
                _fmt(block["retrieval_precision"], base.get("retrieval_precision"), pct=True),
                _fmt(block["retrieval_mrr"], base.get("retrieval_mrr")),
            ]
            + [
                _fmt(block["checks"].get(c), base.get("checks", {}).get(c), pct=True)
                for c in checks
            ]
            + [
                "/".join(_fmt(judge.get(k)) for k in JUDGE_FIELDS) if judge else "-",
                str(block["latency_median_s"] or "-"),
            ]
        )
    widths = [max(len(row[i]) for row in table) for i in range(len(header))]
    for row in table:
        lines.append("  ".join(cell.ljust(widths[i]) for i, cell in enumerate(row)).rstrip())
    return "\n".join(lines) + "\n"


def failures(results: list[CaseResult], limit: int = 15) -> str:
    """The cases that missed their chapter, failed a check, scored low with the judge, or erred."""
    out = []
    for r in results:
        problems = []
        if r.error:
            problems.append(f"error: {r.error[:120]}")
        if r.retrieval and not r.retrieval["hit"]:
            got = [s["chapter"] for s in r.sources]
            problems.append(f"expected chapter not retrieved (got {got})")
        problems += [f"failed {name}" for name, ok in r.checks.items() if not ok]
        if r.judge and "error" not in r.judge:
            low = [k for k in JUDGE_FIELDS if r.judge[k] <= 2]
            if low:
                problems.append(f"judge low {'/'.join(low)}: {r.judge['comment'][:100]}")
        if problems:
            query = f" (searched as: {r.search_query})" if r.search_query != r.question else ""
            out.append(
                f"  - {r.id} [{r.kind}] {r.question[:70]}{query}\n      " + "; ".join(problems)
            )
    if not out:
        return "No failures.\n"
    shown = out[:limit]
    more = f"\n  ... and {len(out) - limit} more (see the results file)" if len(out) > limit else ""
    return "\n".join(shown) + more + "\n"


def _apply_judge_decline(result: CaseResult) -> None:
    """For off-syllabus cases with a valid judgement, the judge decides whether the answer
    declined: wording checks miss phrasings ("isn't covered", "outside my scope")."""
    if result.kind == "out_of_scope" and result.judge and "error" not in result.judge:
        result.checks["says_not_covered"] = bool(result.judge["declined"])


def rescore(data: dict, contents: str) -> dict:
    """Recompute the deterministic checks of a saved run from its stored answers.

    For when a check changes: no model is called, and retrieval and judge results are kept.
    """
    cases = {c.id: c for c in load_cases(Path(data["meta"]["cases_file"]))}
    results = []
    for raw in data["cases"]:
        result = CaseResult(**raw)
        case = cases.get(result.id)
        if case is not None and result.answer is not None and result.error is None:
            result.checks = answer_checks(case, result.answer, len(result.sources), contents)
            _apply_judge_decline(result)
        results.append(result)
    meta = {**data["meta"], "rescored_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    return {"meta": meta, "summary": summarize(results), "cases": results}


def save_results(path: Path, meta: dict, summary: dict, results: list[CaseResult]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {"meta": meta, "summary": summary, "cases": [asdict(r) for r in results]}
    path.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")


def load_results(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def run_meta(
    settings, cases_path: Path, n_cases: int, repeat: int, judge_model: str | None
) -> dict:
    return {
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "version": __version__,
        "chat_model": settings.chat_model,
        "embedding_model": settings.embedding_model,
        "judge_model": judge_model,
        "thinking": settings.thinking,
        "top_k": settings.top_k,
        "history_turns": settings.history_turns,
        "max_tokens": settings.max_tokens,
        "cases_file": str(cases_path),
        "cases_sha256": cases_sha256(cases_path),
        "cases": n_cases,
        "repeat": repeat,
    }


# ---------------------------------------------------------------------------------------------
# Draft cases from the interaction log


def cases_from_log(records: list[dict], history_turns: int = 3) -> list[dict]:
    """Draft cases from logged questions, for a person to label.

    Each logged question becomes a case. One asked with earlier turns becomes a ``followup``
    with those turns (rebuilt from the same session) as its history. ``expect_chapters`` is left
    empty on purpose: the right chapter must come from someone who knows the course, not from
    what the tutor happened to retrieve. ``load_cases`` refuses unlabelled in-scope cases.
    """
    interactions = [r for r in records if r.get("type") == "interaction"]
    by_session: dict[str, list[dict]] = {}
    drafts = []
    for r in interactions:
        earlier = by_session.setdefault(r.get("session_id", ""), [])
        turns = earlier[-history_turns:] if r.get("history_turns") else []
        draft = {
            "id": f"log-{r.get('id', '')[:8]}",
            "kind": "followup" if turns else "single",
            "question": r["question"],
            "expect_chapters": [],
            "note": f"From the log, {r.get('timestamp', '')[:10]}; "
            f"tutor retrieved chapters {[s.get('chapter') for s in r.get('sources', [])]}",
        }
        if turns:
            draft["history"] = [{"question": t["question"], "answer": t["answer"]} for t in turns]
        drafts.append(draft)
        if r.get("outcome") == "answered":
            earlier.append({"question": r["question"], "answer": r.get("answer", "")})
    return drafts
