"""The interaction log and the logged answer flow in service.answer()."""

import json
import logging
from pathlib import Path

import pytest

from conftest import KeywordEmbeddings, RecordingChatModel
from stochasticgpt.interactions import Feedback, Interaction, InteractionLog
from stochasticgpt.service import answer, build_index, load_tutor, open_log
from stochasticgpt.tutor import EMPTY_REPLY_ANSWER, NO_CONTEXT_ANSWER


def make_interaction(**overrides) -> Interaction:
    fields = dict(
        question="q",
        interface="cli",
        session_id="s",
        chat_model="c",
        embedding_model="e",
        thinking="off",
        top_k=2,
    )
    return Interaction(**{**fields, **overrides})


def test_log_round_trip(tmp_path: Path):
    log = InteractionLog(tmp_path / "logs" / "interactions.jsonl")
    record = make_interaction(question="What is a Poisson process?")
    log.write(record)
    log.write(Feedback(record.id, "down", "too short"))
    first, second = log.read()
    assert first["type"] == "interaction" and first["question"] == "What is a Poisson process?"
    assert first["id"] == record.id and first["timestamp"].endswith("+00:00")
    assert second == {
        **second,
        "type": "feedback",
        "interaction_id": record.id,
        "rating": "down",
        "comment": "too short",
    }


def test_disabled_log_writes_nothing(tmp_path: Path):
    log = InteractionLog(None)
    log.write(make_interaction())
    assert not log.enabled and log.read() == []
    assert list(tmp_path.iterdir()) == []


def test_unreadable_lines_are_skipped(tmp_path: Path):
    path = tmp_path / "log.jsonl"
    path.write_text('{"type": "interaction", "id": "a"}\nnot json\n[1, 2]\n', encoding="utf-8")
    assert InteractionLog(path).read() == [{"type": "interaction", "id": "a"}]


def test_a_write_failure_is_logged_not_raised(tmp_path: Path, caplog):
    (tmp_path / "taken").mkdir()  # a directory where the log file should be
    with caplog.at_level(logging.WARNING):
        InteractionLog(tmp_path / "taken").write(make_interaction())
    assert "Could not write to the interaction log" in caplog.text


def test_open_log_follows_the_settings(settings):
    assert open_log(settings).path == settings.log_file
    from dataclasses import replace

    assert not open_log(replace(settings, logging=False)).enabled


@pytest.fixture
def logged(settings, tmp_path):
    embeddings = KeywordEmbeddings()
    build_index(settings, embeddings=embeddings)
    log = InteractionLog(tmp_path / "interactions.jsonl")

    def run(question, llm=None, tutor=None):
        tutor = tutor or load_tutor(
            settings, embeddings=embeddings, llm=llm or RecordingChatModel()
        )
        interaction_id, hits, stream = answer(
            tutor, question, settings, log, interface="cli", session_id="session-1"
        )
        text = "".join(stream)
        return interaction_id, hits, text, log.read()

    return run


def test_answer_logs_question_sources_answer_and_timings(logged, settings):
    interaction_id, hits, text, records = logged("How are Poisson interarrival times distributed?")
    (record,) = records
    assert record["id"] == interaction_id
    assert record["outcome"] == "answered" and record["error"] is None
    assert record["answer"] == text and text.startswith("A Poisson process")
    assert record["interface"] == "cli" and record["session_id"] == "session-1"
    assert (record["chat_model"], record["embedding_model"]) == (
        settings.chat_model,
        settings.embedding_model,
    )
    assert [s["rank"] for s in record["sources"]] == [1, 2]
    top = record["sources"][0]
    assert set(top) == {"rank", "source", "chapter", "title", "page", "score"}
    assert top["source"] == hits[0].chunk.source and top["chapter"] == hits[0].chunk.chapter
    assert record["retrieval_ms"] >= 0 and record["answer_ms"] >= 0


def test_answer_marks_an_empty_reply(logged):
    _, _, text, records = logged("Poisson?", llm=RecordingChatModel(reply=""))
    assert text.strip() == EMPTY_REPLY_ANSWER
    assert records[0]["outcome"] == "empty_reply"


def test_answer_marks_no_context(logged):
    class EmptyTutor:
        def recent(self, history):
            return []

        def rewrite(self, question, history=None):
            return question

        def retrieve(self, question, search_query=None):
            return []

        def stream(self, question, hits, history=None, search_query=None):
            yield NO_CONTEXT_ANSWER

    _, hits, _, records = logged("anything", tutor=EmptyTutor())
    assert hits == [] and records[0]["outcome"] == "no_context"


def test_failures_are_recorded_with_their_message(settings, tmp_path):
    log = InteractionLog(tmp_path / "log.jsonl")

    class BrokenRetriever:
        def recent(self, history):
            return []

        def rewrite(self, question, history=None):
            return question

        def retrieve(self, question, search_query=None):
            raise Exception("[429] Too Many Requests")

    with pytest.raises(Exception, match="429"):
        answer(BrokenRetriever(), "q", settings, log, interface="web", session_id="s")
    (record,) = log.read()
    assert record["outcome"] == "error" and "429" in record["error"]

    embeddings = KeywordEmbeddings()
    build_index(settings, embeddings=embeddings)

    class FailingChat(RecordingChatModel):
        def _stream(self, *args, **kwargs):
            raise Exception("[503] Service Unavailable")

    tutor = load_tutor(settings, embeddings=embeddings, llm=FailingChat())
    _, _, stream = answer(tutor, "Poisson?", settings, log, interface="web", session_id="s")
    with pytest.raises(Exception, match="503"):
        list(stream)
    record = log.read()[-1]
    assert record["outcome"] == "error" and "503" in record["error"] and record["sources"]


def test_log_lines_are_valid_json_with_unicode(tmp_path: Path):
    path = tmp_path / "log.jsonl"
    InteractionLog(path).write(make_interaction(question="What is λ in a Poisson process?"))
    assert json.loads(path.read_text(encoding="utf-8"))["question"].startswith("What is λ")


def test_an_answer_cut_off_mid_stream_is_logged_as_interrupted(settings, tmp_path):
    # Happens when the user reloads the page or asks again while an answer is still streaming:
    # Streamlit stops consuming the generator and Python closes it.
    embeddings = KeywordEmbeddings()
    build_index(settings, embeddings=embeddings)
    tutor = load_tutor(settings, embeddings=embeddings, llm=RecordingChatModel())
    log = InteractionLog(tmp_path / "log.jsonl")
    _, _, stream = answer(tutor, "Poisson?", settings, log, interface="web", session_id="s")
    first = next(stream)
    stream.close()
    (record,) = log.read()
    assert record["outcome"] == "interrupted"
    assert record["answer"] == first
