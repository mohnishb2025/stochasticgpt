import pytest
from langchain_core.messages import HumanMessage, SystemMessage

from conftest import KeywordEmbeddings, RecordingChatModel
from stochasticgpt.ingest import Chunk
from stochasticgpt.service import build_index, load_tutor
from stochasticgpt.tutor import (
    EMPTY_REPLY_ANSWER,
    NO_CONTEXT_ANSWER,
    SYSTEM_PROMPT,
    Tutor,
    _text,
    build_messages,
)
from stochasticgpt.vectorstore import Hit


def test_build_messages_numbers_the_excerpts_and_ends_with_the_question():
    hits = [
        Hit(Chunk(0, "ch4.pdf", 7, "Markov property text"), 0.9),
        Hit(Chunk(5, "ch5.pdf", 2, "Poisson text"), 0.8),
    ]
    system, user = build_messages("What is the Markov property?", hits)
    assert isinstance(system, SystemMessage) and system.content == SYSTEM_PROMPT
    assert isinstance(user, HumanMessage)
    assert "[1] ch4.pdf, PDF page 7\nMarkov property text" in user.content
    assert "[2] ch5.pdf, PDF page 2\nPoisson text" in user.content
    assert user.content.rstrip().endswith("Question: What is the Markov property?")


def test_system_prompt_keeps_the_original_tutoring_brief():
    for phrase in (
        "IND ENG 173",
        "step by step",
        "college student",
        "only the course excerpts",
        "by number only",
    ):
        assert phrase in SYSTEM_PROMPT


def test_ask_retrieves_then_answers_from_the_excerpts(settings):
    embeddings, chat = KeywordEmbeddings(), RecordingChatModel()
    build_index(settings, embeddings=embeddings)
    tutor = load_tutor(settings, embeddings=embeddings, llm=chat)

    answer = tutor.ask("  How are interarrival times of a Poisson process distributed?  ")

    assert answer.question.startswith("How are")
    assert answer.text.strip() == chat.reply
    assert answer.sources[0].chunk.source == "chapter5.pdf"
    assert len(answer.sources) == settings.top_k
    sent = chat.calls[0][1].content
    assert "[1] Chapter 5: The Exponential Distribution and the Poisson Process, PDF page 1" in sent
    assert "interarrival times are exponential" in sent


def test_no_hits_means_no_model_call():
    chat = RecordingChatModel()
    tutor = Tutor(store=None, embeddings=KeywordEmbeddings(), llm=chat)
    assert list(tutor.stream("anything", [])) == [NO_CONTEXT_ANSWER]
    assert chat.calls == []


def test_empty_question_is_rejected(settings):
    embeddings = KeywordEmbeddings()
    build_index(settings, embeddings=embeddings)
    tutor = load_tutor(settings, embeddings=embeddings, llm=RecordingChatModel())
    with pytest.raises(ValueError, match="empty"):
        tutor.ask("   ")


def test_text_handles_string_and_content_block_lists():
    assert _text("plain") == "plain"
    assert _text([{"type": "text", "text": "a"}, {"type": "reasoning", "text": "x"}, "b"]) == "ab"


def test_a_reply_with_no_text_explains_the_token_budget():
    # Reasoning models can stream only reasoning and stop at the token limit.
    hits = [Hit(Chunk(0, "a.pdf", 1, "text"), 0.5)]
    tutor = Tutor(store=None, embeddings=KeywordEmbeddings(), llm=RecordingChatModel(reply=""))
    assert "".join(tutor.stream("q", hits)).strip() == EMPTY_REPLY_ANSWER


def test_weakly_matching_excerpts_come_with_a_warning():
    from stochasticgpt.tutor import WEAK_MATCH_SCORE

    weak = [Hit(Chunk(0, "a.pdf", 1, "text"), WEAK_MATCH_SCORE - 0.1)]
    strong = [Hit(Chunk(0, "a.pdf", 1, "text"), WEAK_MATCH_SCORE + 0.1)]
    weak_message = build_messages("What is the capital of France?", weak)[-1].content
    assert "match the question only weakly (best similarity 0.15)" in weak_message
    assert "outside the course material" in weak_message
    assert "only weakly" not in build_messages("q", strong)[-1].content


def test_system_prompt_forbids_general_knowledge_and_requires_citations():
    assert "do not answer it from your own knowledge" in SYSTEM_PROMPT
    assert "must contain at least one citation" in SYSTEM_PROMPT
    assert "L = \\lambda_a W [1]" in SYSTEM_PROMPT
