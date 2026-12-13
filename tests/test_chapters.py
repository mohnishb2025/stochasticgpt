"""Chapter detection, chapter headings in the index, and chapter-aware retrieval."""

import json
from pathlib import Path

import pytest

from conftest import KeywordEmbeddings, RecordingChatModel, make_pdf
from stochasticgpt.ingest import Chunk, SourceFile, detect_chapter, ingest_directory
from stochasticgpt.service import build_index, load_tutor
from stochasticgpt.tutor import build_messages, contents_list, mentioned_chapters
from stochasticgpt.vectorstore import (
    MANIFEST_FILE,
    IndexMismatchError,
    VectorStore,
    embedding_text,
)


@pytest.mark.parametrize(
    ("first_page", "expected"),
    [
        ("Queueing Theory\n8.1 Introduction\nIn this chapter", (8, "Queueing Theory")),
        (
            "Brownian Motion and\nStationary Processes\n10.1 Brownian Motion\nLet us",
            (10, "Brownian Motion and Stationary Processes"),
        ),
        (
            "Conditional\nProbability and\nConditional\nExpectation\n3.1 Introduction\nOne",
            (3, "Conditional Probability and Conditional Expectation"),
        ),
    ],
)
def test_detect_chapter_reads_number_and_title_from_the_first_page(first_page, expected):
    assert detect_chapter(first_page, "whatever.pdf") == expected


@pytest.mark.parametrize(
    "first_page",
    [
        "Solutions to Starred\nExercises\nChapter 1\n2. S ={(r, g)}",  # the appendix
        "Lecture notes\nweek three",  # no section heading at all
        "8.1 Introduction\nheading on the first line, so there is no title",
        "A very long opening paragraph " * 5 + "\n2.1 Something",  # "title" too long
    ],
)
def test_pages_without_a_chapter_opening_get_no_number(first_page):
    chapter, title = detect_chapter(first_page, "notes/week_3-markov.pdf")
    assert chapter is None
    assert title == "week 3 markov"


def test_ingest_puts_chapter_and_title_on_files_and_chunks(textbook_dir: Path):
    make_pdf(textbook_dir / "Appendix.pdf", ["Solutions to Starred\nExercises\n1. answer"])
    result = ingest_directory(textbook_dir, chunk_size=200, chunk_overlap=20)
    files = {f.file: (f.chapter, f.title) for f in result.files}
    assert files == {
        "Appendix.pdf": (None, "Appendix"),
        "chapter4.pdf": (4, "Markov Chains"),
        "chapter5.pdf": (5, "The Exponential Distribution and the Poisson Process"),
        "queues/chapter8.pdf": (8, "Queueing Theory"),
    }
    for chunk in result.chunks:
        assert (chunk.chapter, chunk.title) == files[chunk.source]
    page3 = next(c for c in result.chunks if c.source == "chapter4.pdf" and c.page == 3)
    assert page3.heading == "Chapter 4: Markov Chains"  # later pages inherit the chapter


def test_embedded_text_starts_with_the_chapter_heading():
    chunk = Chunk(0, "ch8.pdf", 5, "The M/M/1 queue.", chapter=8, title="Queueing Theory")
    assert embedding_text(chunk) == "Chapter 8: Queueing Theory\nThe M/M/1 queue."
    assert embedding_text(Chunk(1, "notes.pdf", 1, "Plain.", title="notes")) == "notes\nPlain."
    assert embedding_text(Chunk(2, "x.pdf", 1, "Bare.")) == "Bare."


def test_build_embeds_headings_but_stores_the_original_text(settings):
    class RecordingEmbeddings(KeywordEmbeddings):
        texts: list[str] = []

        def embed_documents(self, texts):
            RecordingEmbeddings.texts.extend(texts)
            return super().embed_documents(texts)

    store, _ = build_index(settings, embeddings=RecordingEmbeddings())
    assert RecordingEmbeddings.texts[0].startswith("Chapter 4: Markov Chains\nMarkov Chains")
    assert not store.chunks[0].text.startswith("Chapter 4:")


def test_an_old_v1_index_must_be_rebuilt(settings):
    build_index(settings, embeddings=KeywordEmbeddings())
    path = settings.index_dir / MANIFEST_FILE
    data = json.loads(path.read_text())
    data["schema_version"] = 1
    path.write_text(json.dumps(data))
    with pytest.raises(IndexMismatchError, match="v1 is not supported"):
        VectorStore.load(settings.index_dir, settings.embedding_model)


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("Explain chapter 8", {8}),
        ("What is in Ch. 4 and chapter 5?", {4, 5}),
        ("summarise ch8 please", {8}),
        ("Compare chapters 4 and 5", {4, 5}),
        ("chapters 4, 5 or 8?", {4, 5, 8}),
        ("chapter eight", set()),  # spelled-out numbers are not recognised
        ("Explain chapter 12", set()),  # not in the index
        ("What is a Markov chain?", set()),
    ],
)
def test_mentioned_chapters(question, expected):
    assert mentioned_chapters(question, available={4, 5, 8}) == expected


def test_naming_a_chapter_restricts_retrieval_to_it(settings):
    embeddings = KeywordEmbeddings()
    build_index(settings, embeddings=embeddings)
    tutor = load_tutor(settings, embeddings=embeddings, llm=RecordingChatModel())
    # Without the filter this Poisson question ranks chapter 5 first.
    unfiltered = tutor.retrieve("Poisson process interarrival times")
    assert unfiltered[0].chunk.chapter == 5
    hits = tutor.retrieve("Poisson process interarrival times in chapter 8")
    assert hits and {h.chunk.chapter for h in hits} == {8}


def test_contents_list_orders_chapters_then_the_rest():
    docs = [
        SourceFile("b.pdf", "x", 1, chapter=10, title="Brownian Motion"),
        SourceFile("Appendix.pdf", "x", 1, title="Appendix"),
        SourceFile("a.pdf", "x", 1, chapter=2, title="Random Variables"),
    ]
    assert contents_list(docs) == (
        "- Chapter 2: Random Variables\n- Chapter 10: Brownian Motion\n- Appendix"
    )


def test_the_system_prompt_lists_every_indexed_chapter(settings):
    embeddings, chat = KeywordEmbeddings(), RecordingChatModel()
    build_index(settings, embeddings=embeddings)
    tutor = load_tutor(settings, embeddings=embeddings, llm=chat)
    tutor.ask("What chapters do you have?")
    system = chat.calls[0][0].content
    assert "Course material in the index:" in system
    for heading in ("Chapter 4: Markov Chains", "Chapter 8: Queueing Theory"):
        assert f"- {heading}" in system


def test_build_messages_without_contents_has_no_contents_section():
    system, _ = build_messages("q", [])
    assert "Course material in the index" not in system.content
