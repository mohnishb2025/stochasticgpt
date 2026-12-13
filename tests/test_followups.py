"""Follow-up questions: rewriting them for search and sending the conversation to the model."""

from dataclasses import replace

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from conftest import KeywordEmbeddings, RecordingChatModel
from stochasticgpt.config import ConfigError, Settings
from stochasticgpt.interactions import InteractionLog
from stochasticgpt.report import build_report
from stochasticgpt.service import answer, build_index, load_tutor
from stochasticgpt.tutor import (
    HISTORY_ANSWER_CHARS,
    REWRITE_PROMPT,
    Turn,
    _clean_rewrite,
    build_messages,
    needs_rewrite,
)

HISTORY = [
    Turn("go into detail of chapter 4", "Chapter 4 covers Markov chains and their transitions."),
]


def query(text: str) -> str:
    return f"<query>{text}</query>"


@pytest.fixture
def tutor_and_chat(settings):
    embeddings = KeywordEmbeddings()
    build_index(settings, embeddings=embeddings)
    chat = RecordingChatModel()
    settings = replace(settings, history_turns=3)
    return load_tutor(settings, embeddings=embeddings, llm=chat), chat, settings


def test_history_setting():
    assert Settings().history_turns == 3
    assert Settings.from_env({"STOCHASTICGPT_HISTORY_TURNS": "0"}).history_turns == 0
    with pytest.raises(ConfigError, match="HISTORY_TURNS"):
        Settings.from_env({"STOCHASTICGPT_HISTORY_TURNS": "11"})


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("explain this process to me like i am a three yesr old?", True),
        ("what are differentr aspects of thsi chapter?", True),  # typo of "this"
        ("why?", True),  # short questions usually lean on the conversation
        ("and chapter 4?", True),
        ("go into detail of chapter 3??", False),  # stands on its own
        ("What is the memoryless property of the exponential distribution?", False),
    ],
)
def test_needs_rewrite(question, expected):
    assert needs_rewrite(question) is expected


def test_a_first_question_is_not_rewritten_and_costs_no_extra_call(tutor_and_chat):
    tutor, chat, _ = tutor_and_chat
    assert tutor.rewrite("explain this", history=[]) == "explain this"
    assert chat.calls == []


def test_a_standalone_question_is_not_rewritten_even_with_history(tutor_and_chat):
    tutor, chat, _ = tutor_and_chat
    question = "go into detail of chapter 3 conditional probability"
    assert tutor.rewrite(question, HISTORY) == question
    assert chat.calls == []


def test_a_follow_up_is_rewritten_from_the_conversation(tutor_and_chat):
    tutor, chat, _ = tutor_and_chat
    chat.invoke_replies = [query("Explain Markov chain transitions (chapter 4) like I am three.")]
    rewritten = tutor.rewrite("explain this process like i am three", HISTORY)
    assert rewritten == "Explain Markov chain transitions (chapter 4) like I am three."
    system, user = chat.calls[0]
    assert system.content == REWRITE_PROMPT
    assert "Student: go into detail of chapter 4" in user.content
    assert "Tutor: Chapter 4 covers Markov chains" in user.content
    assert user.content.endswith("Latest message: explain this process like i am three")


@pytest.mark.parametrize(
    ("reply", "expected"),
    [
        ("<query>Explain chapter 3.</query>", "Explain chapter 3."),
        ("Sure! <query> “Explain\n chapter 3.” </query> I replaced 'this'.", "Explain chapter 3."),
        # No tags: the model answered or explained instead of rewriting.
        ("Based on the conversation, the student meant chapter 11.", "original question"),
        ("<query></query>", "original question"),
        (query("x" * 301), "original question"),
        # Repeating an earlier question of the conversation is a known failure.
        (query("Go into detail of chapter 4!"), "original question"),
    ],
)
def test_rewrite_replies_are_cleaned_or_rejected(reply, expected):
    assert _clean_rewrite(reply, "original question", HISTORY) == expected


def test_history_off_means_no_rewrite_and_no_history(settings):
    embeddings, chat = KeywordEmbeddings(), RecordingChatModel()
    build_index(settings, embeddings=embeddings)
    tutor = load_tutor(replace(settings, history_turns=0), embeddings=embeddings, llm=chat)
    tutor.ask("explain this process", HISTORY)
    assert len(chat.calls) == 1  # the answer only
    assert [type(m) for m in chat.calls[0]] == [SystemMessage, HumanMessage]


def test_only_the_last_history_turns_are_used(tutor_and_chat):
    tutor, _, _ = tutor_and_chat
    history = [Turn(f"q{i}", f"a{i}") for i in range(5)]
    assert [t.question for t in tutor.recent(history)] == ["q2", "q3", "q4"]


def test_build_messages_puts_earlier_turns_between_rules_and_question():
    long_answer = "x" * (HISTORY_ANSWER_CHARS + 50)
    messages = build_messages("explain this", [], history=[Turn("first question", long_answer)])
    assert [type(m) for m in messages] == [SystemMessage, HumanMessage, AIMessage, HumanMessage]
    assert messages[1].content == "first question"
    assert messages[2].content.endswith(" ...") and len(messages[2].content) < len(long_answer)
    assert messages[3].content.endswith("Question: explain this")


def test_the_rewrite_is_used_for_search_but_not_shown_to_the_model(tutor_and_chat):
    tutor, chat, _ = tutor_and_chat
    chat.invoke_replies = [query("Explain queueing theory waiting lines")]
    result = tutor.ask("tell me more about that", HISTORY)
    assert result.search_query == "Explain queueing theory waiting lines"
    assert result.sources[0].chunk.chapter == 8  # found through the rewrite's words
    answer_messages = chat.calls[-1]
    assert answer_messages[1].content == HISTORY[0].question  # the model sees the conversation
    assert "queueing theory waiting lines" not in answer_messages[-1].content
    assert answer_messages[-1].content.endswith("Question: tell me more about that")


def test_only_chapters_the_user_typed_filter_the_search(tutor_and_chat):
    tutor, chat, _ = tutor_and_chat
    # A rewrite that names a chapter does not lock the search into it...
    chat.invoke_replies = [query("Poisson process interarrival times in chapter 8")]
    hits = tutor.retrieve("more on this", "Poisson process interarrival times in chapter 8")
    assert hits[0].chunk.chapter == 5
    # ...but a chapter the user typed does.
    hits = tutor.retrieve("this in chapter 8", "Poisson process interarrival times")
    assert {h.chunk.chapter for h in hits} == {8}


def test_follow_ups_are_logged_with_their_search_query(tutor_and_chat, tmp_path):
    tutor, chat, settings = tutor_and_chat
    chat.invoke_replies = [query("Explain Markov chain transitions and recurrent states")]
    log = InteractionLog(tmp_path / "log.jsonl")
    _, _, stream = answer(
        tutor, "and this?", settings, log, interface="web", session_id="s", history=HISTORY
    )
    "".join(stream)
    (record,) = log.read()
    assert record["search_query"] == "Explain Markov chain transitions and recurrent states"
    assert record["history_turns"] == 1 and record["rewrite_ms"] >= 0
    assert record["sources"][0]["chapter"] == 4

    text = build_report(log.read(), weak_score=0.99)
    assert "1 asked with earlier turns as context; 1 rewritten for search" in text
    assert "and this?  (searched as: Explain Markov chain transitions" in text


def test_a_question_without_history_is_logged_unchanged(tutor_and_chat, tmp_path):
    tutor, _, settings = tutor_and_chat
    log = InteractionLog(tmp_path / "log.jsonl")
    "".join(answer(tutor, "Poisson?", settings, log, interface="cli", session_id="s")[2])
    (record,) = log.read()
    assert record["search_query"] == "Poisson?" and record["history_turns"] == 0
