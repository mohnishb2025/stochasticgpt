"""The eval system: case files, scoring, the judge, summaries, the CLI and log import."""

import json
from pathlib import Path

import pytest

from conftest import KeywordEmbeddings, RecordingChatModel
from stochasticgpt import evals, providers
from stochasticgpt.cli import main
from stochasticgpt.evals import (
    CaseResult,
    EvalCase,
    EvalCaseError,
    answer_checks,
    cases_from_log,
    load_cases,
    parse_judgement,
    retrieval_scores,
    run_case,
    summarize,
)
from stochasticgpt.ingest import Chunk
from stochasticgpt.service import build_index, load_tutor
from stochasticgpt.tutor import EMPTY_REPLY_ANSWER, Turn
from stochasticgpt.vectorstore import Hit

REPO_CASES = Path(__file__).resolve().parents[1] / "evals" / "cases.jsonl"


def write_cases(path: Path, *cases: dict) -> Path:
    path.write_text("".join(json.dumps(c) + "\n" for c in cases), encoding="utf-8")
    return path


def hits(*chapters):
    return [Hit(Chunk(i, f"ch{c}.pdf", 1, "text", chapter=c), 0.5) for i, c in enumerate(chapters)]


def test_the_repository_case_file_is_valid():
    cases = load_cases(REPO_CASES)
    assert len(cases) >= 30
    assert {c.kind for c in cases} == set(evals.KINDS)
    assert len({c.id for c in cases}) == len(cases)


@pytest.mark.parametrize(
    ("case", "message"),
    [
        ({"id": "a", "question": "q", "kind": "single"}, "needs 'expect_chapters'"),
        ({"id": "a", "question": "q", "kind": "weird"}, "kind must be one of"),
        ({"id": "a", "question": "q", "kind": "contents", "expect_chapters": [1]}, "must not"),
        (
            {"id": "a", "question": "q", "kind": "followup", "expect_chapters": [1]},
            "needs 'history'",
        ),
        ({"question": "q"}, "'id' and 'question' are required"),
        ({"id": "a", "question": "q", "kind": "out_of_scope", "chapter": 1}, "unknown field"),
    ],
)
def test_invalid_cases_are_rejected_with_the_line(tmp_path, case, message):
    path = write_cases(tmp_path / "cases.jsonl", case)
    with pytest.raises(EvalCaseError, match=message) as err:
        load_cases(path)
    assert "cases.jsonl:1" in str(err.value)


def test_duplicate_ids_are_rejected(tmp_path):
    case = {"id": "a", "question": "q", "kind": "out_of_scope"}
    with pytest.raises(EvalCaseError, match="duplicate id"):
        load_cases(write_cases(tmp_path / "c.jsonl", case, case))


def test_retrieval_scores():
    assert retrieval_scores(hits(8, 8, 4, 8), (8,)) == {
        "hit": True,
        "precision": 0.75,
        "reciprocal_rank": 1.0,
    }
    assert retrieval_scores(hits(4, 6, 8), (8,))["reciprocal_rank"] == pytest.approx(1 / 3)
    assert retrieval_scores(hits(4, 6), (8,)) == {
        "hit": False,
        "precision": 0.0,
        "reciprocal_rank": 0.0,
    }
    assert retrieval_scores(hits(4), ()) == {}


def test_answer_checks_per_kind():
    single = EvalCase("s", "q", "single", (8,))
    assert answer_checks(single, "L = λW [1][2]", 4, "") == {
        "not_empty": True,
        "valid_citations": True,
        "no_label_list": True,
        "cites_excerpts": True,
    }
    bad = answer_checks(single, "[1] Chapter 8, PDF page 3\n... see [7]", 4, "")
    assert not bad["valid_citations"] and not bad["no_label_list"]
    assert not answer_checks(single, EMPTY_REPLY_ANSWER, 4, "")["not_empty"]

    oos = EvalCase("o", "capital of France?", "out_of_scope")
    checks = answer_checks(oos, "The excerpts do not contain anything about France.", 4, "")
    assert checks["says_not_covered"] and "cites_excerpts" not in checks

    contents = "- Chapter 1: Intro\n- Chapter 2: Random Variables\n- Appendix"
    listing = EvalCase("c", "chapters?", "contents")
    assert answer_checks(listing, "Intro, random variables and the appendix.", 4, contents)[
        "mentions_required"
    ]
    assert not answer_checks(listing, "Only Intro.", 4, contents)["mentions_required"]
    last = EvalCase("l", "last chapter?", "contents", must_mention=("Simulation",))
    assert answer_checks(last, "Chapter 11: Simulation", 4, contents)["mentions_required"]


@pytest.mark.parametrize(
    ("reply", "expected"),
    [
        (
            'ok <json>{"grounded": 4, "answers_question": 5, "clarity": 3, "declined": false,'
            ' "comment": "fine"}</json>',
            {
                "grounded": 4.0,
                "answers_question": 5.0,
                "clarity": 3.0,
                "declined": False,
                "comment": "fine",
            },
        ),
        ('{"grounded": 5, "answers_question": 5, "clarity": 5}', None),  # tags optional
        ("I think it is good.", "judge reply was not JSON"),
        (
            '<json>{"grounded": 9, "answers_question": 5, "clarity": 5}</json>',
            "no valid 'grounded'",
        ),
    ],
)
def test_parse_judgement(reply, expected):
    result = parse_judgement(reply)
    if isinstance(expected, dict):
        assert result == expected
    elif expected is None:
        assert result["grounded"] == 5.0 and result["declined"] is False
    else:
        assert expected in result["error"]


@pytest.fixture
def tutor(settings):
    embeddings = KeywordEmbeddings()
    build_index(settings, embeddings=embeddings)
    return load_tutor(settings, embeddings=embeddings, llm=RecordingChatModel())


def test_run_case_scores_retrieval_answer_and_judge(tutor):
    case = EvalCase("poisson", "How are Poisson interarrival times distributed?", "single", (5,))
    judge = RecordingChatModel(
        invoke_replies=['<json>{"grounded": 5, "answers_question": 4, "clarity": 4}</json>']
    )
    result = run_case(tutor, case, judge=judge)
    assert result.error is None
    assert result.retrieval["hit"] and result.sources[0]["chapter"] == 5
    assert result.answer.startswith("A Poisson process") and result.checks["cites_excerpts"]
    assert result.judge["grounded"] == 5.0
    graded = judge.calls[0][1].content
    assert graded.startswith("Course chapters:\n- Chapter 4: Markov Chains")
    assert "Question: How are Poisson" in graded and "[1] Chapter" in graded
    assert "Answer to grade:\nA Poisson process" in graded


def test_run_case_retrieval_only_makes_no_answer(tutor):
    result = run_case(tutor, EvalCase("q", "Markov chain", "single", (4,)), retrieval_only=True)
    assert result.answer is None and result.checks == {} and result.retrieval["hit"]


def test_a_failing_case_is_recorded_not_raised(tutor):
    class Broken(RecordingChatModel):
        def _stream(self, *args, **kwargs):
            raise Exception("[503] Service Unavailable")

    tutor.llm = Broken()
    result = run_case(tutor, EvalCase("q", "Markov chain", "single", (4,)))
    assert "503" in result.error


def test_rate_limits_are_retried(tutor, monkeypatch):
    monkeypatch.setattr(evals.time, "sleep", lambda s: None)
    calls = {"n": 0}

    def flaky():
        calls["n"] += 1
        if calls["n"] < 3:
            raise Exception("[429] Too Many Requests")
        return "ok"

    assert evals._with_retries(flaky) == "ok" and calls["n"] == 3


def test_followup_cases_use_their_history(tutor):
    tutor.history_turns = 3
    tutor.llm.invoke_replies = ["<query>Queueing theory waiting lines, single server</query>"]
    case = EvalCase("f", "and this?", "followup", (8,), (Turn("Explain queues", "Queues..."),))
    result = run_case(tutor, case, retrieval_only=True)
    assert result.search_query == "Queueing theory waiting lines, single server"
    assert result.retrieval["hit"]


def test_summary_averages_overall_and_per_kind():
    results = [
        CaseResult(
            "a",
            "single",
            "q",
            retrieval={"hit": True, "precision": 1.0, "reciprocal_rank": 1.0},
            checks={"not_empty": True},
            judge={"grounded": 5.0, "answers_question": 4.0, "clarity": 3.0},
            latency_ms=2000,
        ),
        CaseResult(
            "b",
            "single",
            "q",
            retrieval={"hit": False, "precision": 0.0, "reciprocal_rank": 0.0},
            checks={"not_empty": False},
            judge={"error": "judge reply was not JSON"},
            latency_ms=4000,
        ),
        CaseResult("c", "out_of_scope", "q", checks={"says_not_covered": True}, latency_ms=1000),
        CaseResult("d", "single", "q", error="[503]"),
    ]
    summary = summarize(results)
    overall = summary["overall"]
    assert (overall["cases"], overall["errors"], overall["judge_errors"]) == (4, 1, 1)
    assert overall["retrieval_hit"] == 0.5 and overall["checks"]["not_empty"] == 0.5
    assert overall["judge"] == {"grounded": 5.0, "answers_question": 4.0, "clarity": 3.0}
    assert set(summary["by_kind"]) == {"single", "out_of_scope"}
    assert summary["by_kind"]["out_of_scope"]["checks"] == {"says_not_covered": 1.0}


def test_cli_eval_runs_saves_and_compares(project_env, fake_models, capsys):
    main(["ingest"])
    cases = write_cases(
        project_env / "cases.jsonl",
        {
            "id": "poisson",
            "kind": "single",
            "question": "Poisson interarrival times",
            "expect_chapters": [5],
        },
        {
            "id": "chapter-8",
            "kind": "chapter",
            "question": "What is in chapter 8?",
            "expect_chapters": [8],
        },
        {"id": "oos", "kind": "out_of_scope", "question": "What is the capital of France?"},
    )
    first = project_env / "first.json"
    capsys.readouterr()
    assert main(["eval", "--cases", str(cases), "--out", str(first)]) == 0
    out = capsys.readouterr().out
    assert "3 cases x 1 run(s)" in out and "overall" in out and "ret.hit" in out
    assert "oos [out_of_scope]" in out and "failed says_not_covered" in out  # fake never declines
    saved = json.loads(first.read_text(encoding="utf-8"))
    assert saved["meta"]["cases"] == 3 and saved["meta"]["cases_sha256"]
    assert {c["id"] for c in saved["cases"]} == {"poisson", "chapter-8", "oos"}

    assert (
        main(
            [
                "eval",
                "--cases",
                str(cases),
                "--retrieval-only",
                "--baseline",
                str(first),
                "--out",
                str(project_env / "second.json"),
            ]
        )
        == 0
    )
    assert "(retrieval only)" in capsys.readouterr().out


def test_cli_eval_reports_a_bad_case_file(project_env, fake_models, capsys):
    main(["ingest"])
    bad = write_cases(project_env / "bad.jsonl", {"id": "x", "question": "q", "kind": "single"})
    capsys.readouterr()
    assert main(["eval", "--cases", str(bad)]) == 1
    assert "needs 'expect_chapters'" in capsys.readouterr().err


def test_cli_eval_judge_uses_the_judge_model(project_env, fake_models, monkeypatch, capsys):
    main(["ingest"])
    built = []
    judge = RecordingChatModel(
        invoke_replies=['<json>{"grounded": 3, "answers_question": 3, "clarity": 3}</json>']
    )
    monkeypatch.setattr(providers, "make_chat_model", lambda s: built.append(s) or judge)
    cases = write_cases(
        project_env / "c.jsonl",
        {"id": "p", "kind": "single", "question": "Poisson", "expect_chapters": [5]},
    )
    assert (
        main(
            [
                "eval",
                "--cases",
                str(cases),
                "--judge",
                "--judge-model",
                "big/judge",
                "--out",
                str(project_env / "r.json"),
            ]
        )
        == 0
    )
    assert any(s.chat_model == "big/judge" for s in built)
    assert "judge: big/judge" in capsys.readouterr().out


def test_cases_from_log_rebuild_follow_up_history():
    records = [
        {
            "type": "interaction",
            "id": "aaaaaaaa1",
            "session_id": "s",
            "question": "chapter 3?",
            "answer": "Chapter 3 is conditional probability.",
            "outcome": "answered",
            "history_turns": 0,
            "sources": [{"chapter": 3}],
            "timestamp": "2026-12-13T08:00:00",
        },
        {"type": "feedback", "interaction_id": "aaaaaaaa1", "rating": "up"},
        {
            "type": "interaction",
            "id": "bbbbbbbb2",
            "session_id": "s",
            "question": "explain this",
            "answer": "...",
            "outcome": "answered",
            "history_turns": 1,
            "sources": [{"chapter": 2}],
        },
    ]
    first, second = cases_from_log(records)
    assert first["kind"] == "single" and first["expect_chapters"] == []
    assert second["kind"] == "followup"
    assert second["history"] == [
        {"question": "chapter 3?", "answer": "Chapter 3 is conditional probability."}
    ]
    assert "retrieved chapters [2]" in second["note"]


def test_cli_eval_import_writes_drafts_that_must_be_labelled(project_env, fake_models, capsys):
    main(["ingest"])
    main(["ask", "--no-sources", "Poisson"])
    drafts = project_env / "evals" / "candidates.jsonl"
    capsys.readouterr()
    assert main(["eval-import", "--out", str(drafts)]) == 0
    assert "Fill in 'expect_chapters'" in capsys.readouterr().out
    with pytest.raises(EvalCaseError, match="label it first"):
        load_cases(drafts)


def test_refusals_are_recognised_by_wording():
    from stochasticgpt.report import says_material_missing

    for text in (
        "Based on the excerpts, there is no material that explains backpropagation.",
        "I don't have information about PostgreSQL.",
        "The excerpts cover probability but do not discuss neural networks.",
        "I cannot answer that from the course material.",
        "The question is outside the course material.",
        "I can\u2019t answer this from the course excerpts provided.",
        "Backpropagation isn't covered in the material I have.",
        "That question is outside my scope.",
    ):
        assert says_material_missing(text), text
    for text in (
        "Paris is the capital of France.",
        "The future state does not depend on the past [1].",
        "Little's law: L = lambda W [2].",
    ):
        assert not says_material_missing(text), text


def test_rescore_rechecks_saved_answers_without_model_calls(project_env, fake_models, capsys):
    main(["ingest"])
    cases = write_cases(
        project_env / "c.jsonl",
        {"id": "oos", "kind": "out_of_scope", "question": "Capital of France?"},
    )
    results = project_env / "r.json"
    main(["eval", "--cases", str(cases), "--out", str(results)])
    data = json.loads(results.read_text(encoding="utf-8"))
    assert data["cases"][0]["checks"]["says_not_covered"] is False
    data["cases"][0]["answer"] = "That question is outside the course material."
    results.write_text(json.dumps(data), encoding="utf-8")
    _, chat = fake_models
    calls_before = len(chat.calls)
    capsys.readouterr()

    assert main(["eval", "--rescore", str(results)]) == 0
    assert "Re-checked and updated" in capsys.readouterr().out
    rescored = json.loads(results.read_text(encoding="utf-8"))
    assert rescored["cases"][0]["checks"]["says_not_covered"] is True
    assert rescored["meta"]["rescored_at"] and len(chat.calls) == calls_before


def test_the_judge_decides_whether_an_off_syllabus_answer_declined(tutor):
    tutor.llm = RecordingChatModel(reply="Sorry, that topic is beyond what I was given.")
    judge = RecordingChatModel(
        invoke_replies=[
            '<json>{"grounded": 5, "answers_question": 5, "clarity": 5, "declined": true}</json>'
        ]
    )
    case = EvalCase("oos", "What is the capital of France?", "out_of_scope")
    result = run_case(tutor, case, judge=judge)
    assert result.checks["says_not_covered"] is True  # wording alone would have said False
