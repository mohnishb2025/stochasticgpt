"""stochasticgpt report: turning the interaction log into a list of things to improve."""

from stochasticgpt.ingest import SourceFile
from stochasticgpt.report import build_report


def interaction(id, question, score=0.5, chapter=8, outcome="answered", answer="Fine.", **extra):
    sources = (
        [
            {
                "rank": 1,
                "source": f"ch{chapter}.pdf",
                "chapter": chapter,
                "title": f"Topic {chapter}",
                "page": 3,
                "score": score,
            }
        ]
        if score is not None
        else []
    )
    return {
        "type": "interaction",
        "id": id,
        "question": question,
        "interface": "web",
        "session_id": extra.get("session_id", "s1"),
        "timestamp": extra.get("ts", "2026-12-12T10:00:00+00:00"),
        "sources": sources,
        "answer": answer,
        "outcome": outcome,
        "error": extra.get("error"),
        "retrieval_ms": 100,
        "answer_ms": extra.get("answer_ms", 1900),
    }


def feedback(id, rating, comment=""):
    return {"type": "feedback", "interaction_id": id, "rating": rating, "comment": comment}


RECORDS = [
    interaction("a", "What is Little's law?", score=0.62),
    interaction("b", "Which chapters do you have?", score=0.17, chapter=4, session_id="s2"),
    interaction(
        "c",
        "Explain the Erlang loss formula",
        score=0.21,
        chapter=8,
        answer="The excerpts do not contain the Erlang loss formula.",
        answer_ms=5900,
    ),
    interaction("d", "Hi", score=None, outcome="no_context", answer="I couldn't find anything"),
    interaction(
        "e",
        "Derive M/M/1",
        outcome="error",
        error="[503] Service Unavailable",
        ts="2026-12-13T09:00:00+00:00",
    ),
    feedback("a", "down"),
    feedback("a", "up"),  # changed their mind: the last rating counts
    feedback("b", "down"),
    feedback("b", "down", "It said only chapters 1-4 exist"),
]


def test_overview_counts_questions_outcomes_sessions_and_time():
    text = build_report(RECORDS)
    assert "5 questions (5 web) in 2 session(s), 2026-12-12 to 2026-12-13" in text
    assert "Outcomes: answered 3, error 1, no_context 1" in text
    assert "Response time: median 2.0s" in text


def test_feedback_uses_the_latest_rating_and_lists_thumbs_down_with_comments():
    text = build_report(RECORDS)
    assert "1 thumbs up, 1 thumbs down" in text
    assert "Which chapters do you have?" in text
    assert "comment: It said only chapters 1-4 exist" in text


def test_weak_retrieval_lists_low_scores_lowest_first():
    text = build_report(RECORDS, weak_score=0.25)
    section = text.split("Weak retrieval")[1].split("\n\n")[0]
    assert "2 question(s)" in section
    assert section.index("0.17") < section.index("0.21")
    assert "Little's law" not in section
    assert "0.62" in build_report(RECORDS, weak_score=0.7).split("Weak retrieval")[1]


def test_answers_saying_material_was_missing_are_listed():
    section = build_report(RECORDS).split("Answers saying the material was missing")[1]
    section = section.split("\n\n")[0]
    assert "2 answer(s)" in section
    assert "Erlang loss formula" in section and "Hi" in section


def test_errors_are_listed_with_their_message():
    section = build_report(RECORDS).split("Errors, empty and interrupted replies")[1]
    assert "error: Derive M/M/1: [503] Service Unavailable" in section


def test_chapter_usage_and_chapters_never_retrieved():
    documents = [
        SourceFile("Appendix.pdf", "x", 1, None, "Appendix"),
        SourceFile("ch10.pdf", "x", 1, 10, "Brownian Motion"),
        SourceFile("ch4.pdf", "x", 1, 4, "Topic 4"),
        SourceFile("ch8.pdf", "x", 1, 8, "Topic 8"),
        SourceFile("ch9.pdf", "x", 1, 9, "Reliability Theory"),
    ]
    text = build_report(RECORDS, documents=documents)
    usage = text.split("Where the best excerpt came from")[1]
    assert "3  Chapter 8: Topic 8" in usage and "1  Chapter 4: Topic 4" in usage
    assert (
        "Never retrieved for any question: Chapter 9: Reliability Theory; "
        "Chapter 10: Brownian Motion; Appendix" in usage
    )


def test_an_empty_log_says_so():
    assert "empty" in build_report([])
    assert "empty" in build_report([feedback("x", "up")])


def test_interrupted_answers_are_listed_with_errors():
    records = [interaction("x", "what are markov chains?", outcome="interrupted", answer="# Wh")]
    section = build_report(records).split("Errors, empty and interrupted replies")[1]
    assert "1 question(s)" in section
    assert "interrupted: what are markov chains?: answer cut off" in section
